// Copyright 2022 ETH Zurich and University of Bologna.
// Solderpad Hardware License, Version 0.51, see LICENSE for details.
// SPDX-License-Identifier: SHL-0.51
//
// Michael Rogenmoser <michaero@iis.ee.ethz.ch>
// Lorenzo Leone <lleone@iis.ee.ethz.ch>
// Raphael Roth <raroth@student.ethz.ch>

`include "common_cells/assertions.svh"
`include "common_cells/registers.svh"

/// The narrow/wide wrapper selects a scalar XY switch for eligible links.
/// All other instances retain the original FlooNoC implementation.
module floo_router
  import floo_pkg::*;
#(
  /// Number of ports
  parameter int unsigned NumRoutes            = 0,
  /// More fine-grained control over number of input ports
  parameter int unsigned NumInput             = NumRoutes,
  /// More fine-grained control over number of output ports
  parameter int unsigned NumOutput            = NumRoutes,
  /// Number of virtual channels
  parameter int unsigned NumVirtChannels      = 0,
  /// Number of physical channels
  parameter int unsigned NumPhysChannels      = 1,
  /// Depth of input FIFOs
  parameter int unsigned InFifoDepth          = 0,
  /// Depth of output FIFOs
  parameter int unsigned OutFifoDepth         = 0,
  /// Routing algorithm
  parameter route_algo_e RouteAlgo            = IdTable,
  /// Parameters, only used for ID-based and XY routing
  parameter int unsigned IdWidth              = 0,
  parameter type         id_t                 = logic[IdWidth-1:0],
  /// Used for ID-based routing
  parameter int unsigned NumAddrRules         = 1,
  /// Configuration parameters for special network topologies
  /// Disables Y->X connections in XYRouting
  parameter bit          XYRouteOpt           = 1'b1,
  /// Disables loopback connections
  parameter bit          NoLoopback           = 1'b1,
  /// Select VC implementation
  parameter floo_pkg::vc_impl_e VcImpl        = floo_pkg::VcNaive,
  /// Parameter for the reduction configuration
  parameter collect_op_be_cfg_t CollectiveCfg    = CollectiveSupportDefaultCfg,
  parameter reduction_cfg_t     RedCfg           = '0,
  /// AXI configurations
  parameter axi_cfg_t    AxiCfgOffload        = '0,
  parameter axi_cfg_t    AxiCfgParallel       = '0,
  /// Various types
  parameter type         addr_rule_t          = logic,
  parameter type         flit_t               = logic,
  parameter type         hdr_t                = logic,
  /// Offload reduction  interface
  parameter type red_req_t                     = logic,
  parameter type red_rsp_t                     = logic,
  /// Link and packed channel views supplied by floo_nw_router.
  parameter bit          NwFast               = 1'b0,
  parameter floo_chan_e  NwLink               = FlooReq,
  parameter type         req_chan_t           = logic,
  parameter type         rsp_chan_t           = logic
) (
  input  logic                                       clk_i,
  input  logic                                       rst_ni,
  input  logic                                       test_enable_i,
  /// Only used for `XYRouting`, tie to '0 otherwise
  input  id_t                                        xy_id_i,
  /// Only used for `IdTable` routing, tie to '0 otherwise
  input  addr_rule_t [NumAddrRules-1:0]              id_route_map_i,
  /// Input channels
  input  logic  [NumInput-1:0][NumVirtChannels-1:0]  valid_i,
  output logic  [NumInput-1:0][NumVirtChannels-1:0]  ready_o,
  input  flit_t [NumInput-1:0][NumPhysChannels-1:0]  data_i,
  output logic  [NumInput-1:0][NumVirtChannels-1:0]  credit_o,
  /// Output channels
  output logic  [NumOutput-1:0][NumVirtChannels-1:0] valid_o,
  input  logic  [NumOutput-1:0][NumVirtChannels-1:0] ready_i,
  output flit_t [NumOutput-1:0][NumPhysChannels-1:0] data_o,
  input  logic  [NumOutput-1:0][NumVirtChannels-1:0] credit_i,
  /// Interface towards reduction offload unit
  output  red_req_t                 offload_req_o,
  input   red_rsp_t                 offload_rsp_i
);

  // Keep constant functions at module scope for elaboration (IEEE 1800-2023, 13.4.3).
  // Only the scalar mesh specialization below evaluates these masks.
  // Each channel has an LSB of padding (get_max_nw_payload_bits).
  // A five-port mesh has one local port. Its source, destination and
  // collective mask port numbers are zero. The channel map gives req
  // codes 0..3 and rsp codes 4..6. Every B/R response ends a NoC packet,
  // including non-final R beats whose AXI last remains in the payload.
  function automatic flit_t constant_mask();
    flit_t mask;
    mask = flit_t'(1);
    mask.hdr.dst_id.port_id          = '1;
    mask.hdr.src_id.port_id          = '1;
    mask.hdr.collective_mask.port_id = '1;
    if (NwLink != FlooWide) mask.hdr.axi_ch = nw_ch_e'(4'b1100);
    if (NwLink == FlooRsp) mask.hdr.last = 1'b1;
    return mask;
  endfunction

  function automatic flit_t constant_value();
    flit_t value;
    value = '0;
    if (NwLink == FlooRsp) begin
      value.hdr.axi_ch = NarrowB;
      value.hdr.last = 1'b1;
    end
    return value;
  endfunction

  if (NwFast) begin : gen_fast
    logic  [NumInput-1:0]  fast_valid_in, fast_ready_out;
    flit_t [NumInput-1:0]  fast_data_in;
    logic  [NumOutput-1:0] fast_valid_out, fast_ready_in;
    flit_t [NumOutput-1:0] fast_data_out;

    localparam int unsigned FlitBits = $bits(flit_t);
    localparam logic [FlitBits-1:0] ConstBits = constant_mask();
    localparam logic [FlitBits-1:0] ConstVals = constant_value();
    for (genvar i = 0; i < NumInput; i++) begin : gen_in_map
      logic [FlitBits-1:0] in_bits;
      assign in_bits           = data_i[i][0];
      assign fast_valid_in[i]  = valid_i[i][0];
      assign fast_data_in[i]   = flit_t'((in_bits & ~ConstBits) | (ConstVals & ConstBits));
      assign ready_o[i][0]     = fast_ready_out[i];
      assign credit_o[i][0]    = 1'b1;
    end
    for (genvar o = 0; o < NumOutput; o++) begin : gen_out_map
      logic [FlitBits-1:0] out_bits;
      assign out_bits          = fast_data_out[o];
      assign valid_o[o][0]     = fast_valid_out[o];
      assign data_o[o][0]      = flit_t'((out_bits & ~ConstBits) | (ConstVals & ConstBits));
      assign fast_ready_in[o]  = ready_i[o][0];
    end

    floo_user_fast_router #(
      .NumInput       ( NumInput       ),
      .NumOutput      ( NumOutput      ),
      .InFifoDepth    ( InFifoDepth    ),
      .OutFifoDepth   ( OutFifoDepth   ),
      .XYRouteOpt     ( XYRouteOpt     ),
      .NoLoopback     ( NoLoopback     ),
      .CollectiveCfg  ( CollectiveCfg  ),
      .req_chan_t     ( req_chan_t     ),
      .rsp_chan_t     ( rsp_chan_t     ),
      .id_t           ( id_t           ),
      .flit_t         ( flit_t         ),
      .hdr_t          ( hdr_t          )
    ) i_fast_router (
      .clk_i,
      .rst_ni,
      .xy_id_i,
      .valid_i ( fast_valid_in  ),
      .ready_o ( fast_ready_out ),
      .data_i  ( fast_data_in   ),
      .valid_o ( fast_valid_out ),
      .ready_i ( fast_ready_in  ),
      .data_o  ( fast_data_out  )
    );

    // No sequential (offload) reductions are supported in this configuration
    assign offload_req_o = '0;

  end else begin : gen_ref
    floo_user_router_ref #(
      .NumRoutes       ( NumRoutes       ),
      .NumInput        ( NumInput        ),
      .NumOutput       ( NumOutput       ),
      .NumVirtChannels ( NumVirtChannels ),
      .NumPhysChannels ( NumPhysChannels ),
      .InFifoDepth     ( InFifoDepth     ),
      .OutFifoDepth    ( OutFifoDepth    ),
      .RouteAlgo       ( RouteAlgo       ),
      .IdWidth         ( IdWidth         ),
      .id_t            ( id_t            ),
      .NumAddrRules    ( NumAddrRules    ),
      .XYRouteOpt      ( XYRouteOpt      ),
      .NoLoopback      ( NoLoopback      ),
      .VcImpl          ( VcImpl          ),
      .CollectiveCfg   ( CollectiveCfg   ),
      .RedCfg          ( RedCfg          ),
      .AxiCfgOffload   ( AxiCfgOffload   ),
      .AxiCfgParallel  ( AxiCfgParallel  ),
      .addr_rule_t     ( addr_rule_t     ),
      .flit_t          ( flit_t          ),
      .hdr_t           ( hdr_t           ),
      .red_req_t       ( red_req_t       ),
      .red_rsp_t       ( red_rsp_t       )
    ) i_ref_router (
      .clk_i,
      .rst_ni,
      .test_enable_i,
      .xy_id_i,
      .id_route_map_i,
      .valid_i,
      .ready_o,
      .data_i,
      .credit_o,
      .valid_o,
      .ready_i,
      .data_o,
      .credit_i,
      .offload_req_o,
      .offload_rsp_i
    );
  end

endmodule


/// Timing-optimized single-channel XY router with collective support.
///
/// The four mesh ports use registered flow control. The local port uses the
/// network interface's buffering and can transfer directly to the switch.
///
/// Input buffer (`InFifoDepth`):
///   0: local input
///   1: single register, registered ready (one flit every second cycle)
///   2: two-entry circular buffer, registered ready (full throughput). The
///      header of the head flit is kept in a dedicated register.
/// Output stage (`OutFifoDepth`):
///   0: local output
///   1: single register, registered ready towards the switch (one flit every
///      second cycle)
///   2: two-entry circular buffer, registered ready towards the switch (full
///      throughput). The link is driven through a per-group read multiplexer.
///
/// The route of the head flit is computed during switch allocation.
/// Unicast/multicast flits use per-output wormhole round-robin arbitration.
/// Parallel reductions are decided in two registered stages. Their priority
/// applies at packet boundaries.
module floo_user_fast_router
  import floo_pkg::*;
#(
  parameter int unsigned NumInput             = 5,
  parameter int unsigned NumOutput            = 5,
  parameter int unsigned InFifoDepth          = 2,
  parameter int unsigned OutFifoDepth         = 2,
  parameter bit          XYRouteOpt           = 1'b1,
  parameter bit          NoLoopback           = 1'b0,
  parameter collect_op_be_cfg_t CollectiveCfg = CollectiveSupportDefaultCfg,
  parameter type         req_chan_t           = logic,
  parameter type         rsp_chan_t           = logic,
  parameter type         id_t                 = logic,
  parameter type         flit_t               = logic,
  parameter type         hdr_t                = logic
) (
  input  logic                   clk_i,
  input  logic                   rst_ni,
  input  id_t                    xy_id_i,
  input  logic  [NumInput-1:0]   valid_i,
  output logic  [NumInput-1:0]   ready_o,
  input  flit_t [NumInput-1:0]   data_i,
  output logic  [NumOutput-1:0]  valid_o,
  input  logic  [NumOutput-1:0]  ready_i,
  output flit_t [NumOutput-1:0]  data_o
);

  localparam int unsigned NI = NumInput;
  localparam int unsigned NO = NumOutput;
  localparam int unsigned FlitBits  = $bits(flit_t);
  localparam int unsigned GroupBits = 16;
  localparam int unsigned NumGroups = (FlitBits + GroupBits - 1) / GroupBits;
  // Bits per replicated crossbar select
  localparam int unsigned XbarGroupBits = 32;
  localparam int unsigned NumXbarGroups = (FlitBits + XbarGroupBits - 1) / XbarGroupBits;
  localparam bit EnMcast  = en_multicast_support(CollectiveCfg);
  localparam bit EnRed    = en_parallel_support(CollectiveCfg) && (NI > 1);
  localparam bit EnLsbAnd = CollectiveCfg.EnLsbAnd;

  // Use the exact narrow/wide union layouts. Both B channels travel over
  // the response link, but the two AXI ID and user widths can differ.
  function automatic flit_t fast_insert_w_lsb(flit_t metadata, logic data);
    req_chan_t w_flit;
    w_flit = req_chan_t'(metadata);
    w_flit.narrow_w.payload.data[0] = data;
    return flit_t'(w_flit);
  endfunction

  function automatic logic fast_w_lsb(flit_t metadata);
    req_chan_t w_flit;
    w_flit = req_chan_t'(metadata);
    return w_flit.narrow_w.payload.data[0];
  endfunction

  function automatic logic fast_b_slverr(flit_t metadata);
    rsp_chan_t b_flit;
    b_flit = rsp_chan_t'(metadata);
    if (b_flit.generic.hdr.axi_ch == WideB)
      return b_flit.wide_b.payload.resp == axi_pkg::RESP_SLVERR;
    return b_flit.narrow_b.payload.resp == axi_pkg::RESP_SLVERR;
  endfunction

  // One-hot of the least-significant set bit
  function automatic logic [NI-1:0] fast_lsb(logic [NI-1:0] v);
    logic [NI-1:0] r;
    logic seen;
    seen = 1'b0;
    for (int k = 0; k < NI; k++) begin
      r[k] = v[k] & ~seen;
      seen = seen | v[k];
    end
    return r;
  endfunction

  // Mask of all positions strictly above the (one-hot) position
  function automatic logic [NI-1:0] fast_above(logic [NI-1:0] v);
    logic [NI-1:0] r;
    logic seen;
    seen = 1'b0;
    for (int k = 0; k < NI; k++) begin
      r[k] = seen;
      seen = seen | v[k];
    end
    return r;
  endfunction

  // Acquire multicast packet locks in the same order at all inputs. If two
  // headers contested several outputs independently, each could hold a
  // branch needed by the other. Acquire X before Y and eject locally last.
  // The body beats can use every acquired branch in parallel.
  function automatic logic [NO-1:0] next_branch(logic [NO-1:0] pending);
    logic [NO-1:0] branch;
    branch = '0;
    if      (pending[East])  branch[East]  = 1'b1;
    else if (pending[West])  branch[West]  = 1'b1;
    else if (pending[North]) branch[North] = 1'b1;
    else if (pending[South]) branch[South] = 1'b1;
    else if (pending[Eject]) branch[Eject] = 1'b1;
    return branch;
  endfunction

  typedef logic [$bits(id_t)-1:0] key_id_t;

  // Head of every input
  logic  [NI-1:0]         hv;        // head valid
  flit_t [NI-1:0]         hf;        // head flit (data path)
  hdr_t  [NI-1:0]         hh;        // head header (switch allocation)
  logic  [NI-1:0][NO-1:0] hr_rm;     // outputs to be handshaked
  logic  [NI-1:0][NO-1:0] hr_rmu;    // unicast/multicast requests
  logic  [NI-1:0][NO-1:0] hr_rmr;    // parallel-reduction requests
  logic  [NI-1:0][NI-1:0] hr_em;     // expected reduction inputs
  logic  [NI-1:0]         head_last;
  logic  [NI-1:0]         cross_ready, pop;

  // Handshakes of every output towards every input
  logic [NO-1:0][NI-1:0] mready;
  logic [NI-1:0][NO-1:0] mready_t;
  // Partial multicast handshakes
  logic [NI-1:0][NO-1:0] ph_q, ph_d;

  ///////////
  // Input //
  ///////////

  for (genvar i = 0; i < NI; i++) begin : gen_input

    // Input buffer. High-fanout controls (data enables, head select) are
    // driven by per-group copies of the control flags (self-referencing
    // updates, so the copies are kept); `ready_o` has its own flag copy.
    localparam int unsigned InDepth = (i == Eject) ? 0 : InFifoDepth;
    if (InDepth == 0) begin : gen_no_buffer
      assign hv[i]      = valid_i[i];
      assign hf[i]      = data_i[i];
      assign hh[i]      = data_i[i].hdr;
      assign ready_o[i] = cross_ready[i];
    end else if (InDepth == 1) begin : gen_reg
      // Single register with registered ready
      logic                full_q, rdy_q;
      logic [FlitBits-1:0] data_q, data_in;
      assign data_in    = data_i[i];
      assign ready_o[i] = rdy_q;
      always_ff @(posedge clk_i or negedge rst_ni) begin : proc_full
        if (!rst_ni) begin
          full_q <= 1'b0;
          rdy_q  <= 1'b1;
        end else begin
          full_q <= full_q ? ~pop[i] : valid_i[i];
          rdy_q  <= rdy_q ? ~valid_i[i] : pop[i];
        end
      end
      for (genvar g = 0; g < NumGroups; g++) begin : gen_group
        localparam int unsigned Lo = g * GroupBits;
        localparam int unsigned Hi = ((g + 1) * GroupBits < FlitBits) ?
                                     (g + 1) * GroupBits - 1 : FlitBits - 1;
        logic free_q;
        always_ff @(posedge clk_i or negedge rst_ni) begin : proc_free
          if (!rst_ni) begin
            free_q <= 1'b1;
          end else begin
            free_q <= free_q ? ~valid_i[i] : pop[i];
          end
        end
        always_ff @(posedge clk_i) begin : proc_data
          if (free_q) data_q[Hi:Lo] <= data_in[Hi:Lo];
        end
      end
      assign hv[i] = full_q;
      assign hf[i] = flit_t'(data_q);
      assign hh[i] = hf[i].hdr;
    end else begin : gen_fifo
      // Two-entry circular buffer. Both entries load from the input with
      // registered load enables. The head header is kept in its own register.
      logic                wr_q, rd_q, full_q, empty_q, rdy_q, push;
      logic [FlitBits-1:0] data_in, e0_q, e1_q, head_data;
      hdr_t                hh_q, hh_d;
      flit_t               e0_flit, e1_flit;

      assign data_in    = data_i[i];
      assign ready_o[i] = rdy_q;
      assign push       = valid_i[i] & ~full_q;
      assign e0_flit    = flit_t'(e0_q);
      assign e1_flit    = flit_t'(e1_q);

      always_comb begin : proc_next
        hh_d = hh_q;
        if (empty_q || pop[i]) begin
          hh_d = full_q ? (rd_q ? e0_flit.hdr : e1_flit.hdr) : data_i[i].hdr;
        end
      end

      always_ff @(posedge clk_i or negedge rst_ni) begin : proc_ptr
        if (!rst_ni) begin
          wr_q    <= 1'b0;
          rd_q    <= 1'b0;
          full_q  <= 1'b0;
          empty_q <= 1'b1;
          rdy_q   <= 1'b1;
        end else begin
          if (push)   wr_q <= ~wr_q;
          if (pop[i]) rd_q <= ~rd_q;
          if (push != pop[i]) begin
            full_q  <= push & ~empty_q;
            empty_q <= pop[i] & ~full_q;
            rdy_q   <= ~(push & ~empty_q);
          end
        end
      end

      always_ff @(posedge clk_i) begin : proc_head
        hh_q <= hh_d;
      end

      for (genvar g = 0; g < NumGroups; g++) begin : gen_group
        localparam int unsigned Lo = g * GroupBits;
        localparam int unsigned Hi = ((g + 1) * GroupBits < FlitBits) ?
                                     (g + 1) * GroupBits - 1 : FlitBits - 1;
        // Per-group copies of write pointer, full flag and read pointer
        logic wr_g_q, full_g_q, rd_g_q;
        always_ff @(posedge clk_i or negedge rst_ni) begin : proc_copy
          if (!rst_ni) begin
            wr_g_q   <= 1'b0;
            full_g_q <= 1'b0;
            rd_g_q   <= 1'b0;
          end else begin
            if (push)   wr_g_q <= ~wr_g_q;
            if (pop[i]) rd_g_q <= ~rd_g_q;
            if (push != pop[i]) full_g_q <= push & ~empty_q;
            else                full_g_q <= full_g_q;
          end
        end
        always_ff @(posedge clk_i) begin : proc_entries
          if (~full_g_q & ~wr_g_q) e0_q[Hi:Lo] <= data_in[Hi:Lo];
          if (~full_g_q &  wr_g_q) e1_q[Hi:Lo] <= data_in[Hi:Lo];
        end
        assign head_data[Hi:Lo] = rd_g_q ? e1_q[Hi:Lo] : e0_q[Hi:Lo];
      end

      assign hv[i] = ~empty_q;
      assign hf[i] = flit_t'(head_data);
      assign hh[i] = hh_q;
    end

    // Route computation of the head flit
    logic [NO-1:0] conn;
    for (genvar o = 0; o < NO; o++) begin : gen_conn
      // XY routing never returns a flit through the mesh port it arrived on;
      // only the local port keeps its loopback connection (unless disabled).
      if (((NoLoopback || (i != Eject)) && (i == o)) ||
          (XYRouteOpt && (i == South || i == North) && (o == East || o == West))) begin : gen_off
        assign conn[o] = 1'b0;
      end else begin : gen_on
        assign conn[o] = 1'b1;
      end
    end

    flit_t         rflit;
    id_t           dst;
    logic [NO-1:0] uc_route, mc_route, rm;
    logic [NI-1:0] exp_in;
    logic          is_mc, is_red, multicast_aw;

    always_comb begin : proc_rflit
      rflit     = '0;
      rflit.hdr = hh[i];
    end
    assign dst = id_t'(hh[i].dst_id);

    always_comb begin : proc_xy_route
      uc_route = '0;
      if (dst.x == xy_id_i.x && dst.y == xy_id_i.y) begin
        for (int unsigned o = 0; o < NO; o++) begin
          if (o == (int'(Eject) + int'(dst.port_id))) uc_route[o] = 1'b1;
        end
      end else if (dst.x == xy_id_i.x) begin
        if (dst.y < xy_id_i.y) begin
          uc_route[South] = 1'b1;
        end else begin
          uc_route[North] = 1'b1;
        end
      end else begin
        if (dst.x < xy_id_i.x) begin
          uc_route[West] = 1'b1;
        end else begin
          uc_route[East] = 1'b1;
        end
      end
    end

    if (EnMcast) begin : gen_mcast
      floo_route_xymask #(
        .NumRoutes ( NO     ),
        .flit_t    ( flit_t ),
        .id_t      ( id_t   ),
        .FwdMode   ( 1'b1   )
      ) i_fwd_mask (
        .channel_i   ( rflit    ),
        .xy_id_i     ( xy_id_i  ),
        .route_sel_o ( mc_route )
      );
      assign is_mc = (hh[i].collective_op == Multicast);
    end else begin : gen_no_mcast
      assign mc_route = '0;
      assign is_mc    = 1'b0;
    end

    if (EnRed) begin : gen_red
      floo_route_xymask #(
        .NumRoutes ( NI     ),
        .flit_t    ( flit_t ),
        .id_t      ( id_t   ),
        .FwdMode   ( 1'b0   )
      ) i_bwd_mask (
        .channel_i   ( rflit  ),
        .xy_id_i     ( xy_id_i ),
        .route_sel_o ( exp_in )
      );
      // A reduction is meaningful only on a link that supports its opcode.
      assign is_red = (CollectiveCfg.EnCollectB && (hh[i].collective_op == CollectB)) ||
                      (CollectiveCfg.EnSelectAW && (hh[i].collective_op == SelectAW)) ||
                      (EnLsbAnd && (hh[i].collective_op == LsbAnd));
    end else begin : gen_no_red
      assign exp_in = '0;
      assign is_red = 1'b0;
    end

    assign multicast_aw = is_mc && ((hh[i].axi_ch == NarrowAw) || (hh[i].axi_ch == WideAw));
    assign rm           = (is_mc ? mc_route : uc_route) & conn & {NO{hv[i]}};
    assign hr_rm[i]     = rm;
    assign hr_rmu[i]    = multicast_aw ? next_branch(rm & ~ph_q[i]) : rm & {NO{~is_red}};
    assign hr_rmr[i]    = rm & {NO{is_red}};
    assign hr_em[i]     = exp_in;
    assign head_last[i] = hh[i].last;

    // Input handshake: all expected outputs have been served
    for (genvar o = 0; o < NO; o++) begin : gen_transpose
      assign mready_t[i][o] = mready[o][i];
    end

    if (EnMcast) begin : gen_mcast_ready
      logic [NO-1:0] all_hs;
      assign all_hs         = ph_q[i] | mready_t[i];
      assign cross_ready[i] = &(all_hs | ~hr_rm[i]);
      assign ph_d[i]        = pop[i] ? '0 : all_hs;
    end else begin : gen_ucast_ready
      assign cross_ready[i] = |(mready_t[i] & hr_rm[i]);
      assign ph_d[i]        = '0;
    end
    assign pop[i] = cross_ready[i] & hv[i];
  end

  if (EnMcast) begin : gen_ph_reg
    `FF(ph_q, ph_d, '0)
  end else begin : gen_no_ph_reg
    assign ph_q = '0;
  end

  // Parallel reductions, stage 1: register the reduction view of all heads.
  // Heads popped in this cycle are invalidated. Reduction heads can only be
  // consumed by their own reduction, so the view stays valid until it fires.
  logic [NI-1:0]          s1_v_q;
  logic [NI-1:0][NO-1:0]  s1_rmr_q;
  logic [NI-1:0][NI-1:0]  s1_em_q, s1_match_q, s1_pick_q;
  logic [NI-1:0][3:0]     s1_op_q;
  logic [NI-1:0]          s1_has_slv_q, s1_lsb_q;

  if (EnRed) begin : gen_red_stage1
    logic [NI-1:0][NI-1:0] grp_match;
    logic [NI-1:0]         slverr, wlsb;
    for (genvar i = 0; i < NI; i++) begin : gen_i
      if (CollectiveCfg.EnCollectB) begin : gen_response
        assign slverr[i] = fast_b_slverr(hf[i]);
      end else begin : gen_no_response
        assign slverr[i] = 1'b0;
      end
      if (EnLsbAnd) begin : gen_word
        assign wlsb[i] = fast_w_lsb(hf[i]);
      end else begin : gen_no_word
        assign wlsb[i] = 1'b0;
      end
      for (genvar q = 0; q < NI; q++) begin : gen_q
        if (q == i) begin : gen_self
          assign grp_match[i][q] = 1'b1;
        end else if (q < i) begin : gen_sym
          assign grp_match[i][q] = grp_match[q][i];
        end else begin : gen_cmp
          // Members share the same operation, destination and source
          // region. Masked bits may differ between participating sources.
          assign grp_match[i][q] =
              (hh[i].collective_op == hh[q].collective_op) &&
              (hh[i].axi_ch == hh[q].axi_ch) && (hh[i].last == hh[q].last) &&
              (key_id_t'(hh[i].dst_id) == key_id_t'(hh[q].dst_id)) &&
              (key_id_t'(hh[i].collective_mask) == key_id_t'(hh[q].collective_mask)) &&
              (((key_id_t'(hh[i].src_id) ^ key_id_t'(hh[q].src_id)) &
                 ~key_id_t'(hh[i].collective_mask)) == '0);
        end
      end
    end
    for (genvar i = 0; i < NI; i++) begin : gen_s1
      always_ff @(posedge clk_i or negedge rst_ni) begin : proc_s1_v
        if (!rst_ni) begin
          s1_v_q[i] <= 1'b0;
        end else begin
          s1_v_q[i] <= (|hr_rmr[i]) & ~pop[i];
        end
      end
      always_ff @(posedge clk_i) begin : proc_s1
        s1_rmr_q[i]     <= hr_rmr[i];
        s1_em_q[i]      <= hr_em[i];
        s1_match_q[i]   <= grp_match[i];
        s1_op_q[i]      <= hh[i].collective_op;
        // CollectB: forward the first expected member with a slave error
        s1_pick_q[i]    <= fast_lsb(hr_em[i] & slverr);
        s1_has_slv_q[i] <= |(hr_em[i] & slverr);
        // LsbAnd: AND of the data LSBs of all expected members
        s1_lsb_q[i]     <= &(~hr_em[i] | wlsb);
      end
    end
  end else begin : gen_no_red_stage1
    assign s1_v_q       = '0;
    assign s1_rmr_q     = '0;
    assign s1_em_q      = '0;
    assign s1_match_q   = '0;
    assign s1_pick_q    = '0;
    assign s1_op_q      = '0;
    assign s1_has_slv_q = '0;
    assign s1_lsb_q     = '0;
  end

  ////////////
  // Output //
  ////////////

  logic  [NO-1:0] out_valid, arb_ready;
  flit_t [NO-1:0] out_data;
  logic  [NI-1:0][FlitBits-1:0] hf_bits;
  logic  [NO-1:0][FlitBits-1:0] mux_bits;
  for (genvar i = 0; i < NI; i++) begin : gen_hf_bits
    assign hf_bits[i] = hf[i];
  end

  for (genvar o = 0; o < NO; o++) begin : gen_output
    // Unicast / multicast: wormhole round-robin arbitration.
    // mask_q: input not yet served by a multicast and allowed by the wormhole
    // lock; pm_q[k][j]: input j has round-robin priority over input k.
    logic [NI-1:0]         cand_u, grant_u, mask_q, mask_d, allow_q, allow_d, above_g;
    logic [NI-1:0][NI-1:0] pm_q;
    logic                  valid_u, fire_u, last_g;
    logic [NI-1:0]         red_owner_q;
    logic                  red_v_q, red_take, hold_u;
    localparam int unsigned OutDepth = (o == Eject) ? 0 : OutFifoDepth;

    for (genvar i = 0; i < NI; i++) begin : gen_cand
      assign cand_u[i]  = hr_rmu[i][o] & mask_q[i] & ~(|red_owner_q);
      assign grant_u[i] = cand_u[i] & ~|(cand_u & pm_q[i]);
    end
    assign valid_u = |cand_u;
    assign last_g  = |(grant_u & head_last);
    // An all-ones allow mask denotes a free output. A blocked local flit
    // or a partially served packet holds it until the final handshake.
    assign hold_u   = (OutDepth == 0) && valid_u && !red_take && !arb_ready[o];
    assign red_take = red_v_q & (&allow_q);
    assign fire_u   = arb_ready[o] & valid_u & ~red_take;

    always_comb begin : proc_mask
      allow_d = fire_u ? (last_g ? '1 : grant_u) : (hold_u ? grant_u : allow_q);
      for (int unsigned i = 0; i < NI; i++) begin
        mask_d[i] = allow_d[i] & ~ph_d[i][o];
      end
    end

    always_ff @(posedge clk_i or negedge rst_ni) begin : proc_wormhole
      if (!rst_ni) begin
        allow_q <= '1;
        mask_q  <= '1;
      end else begin
        allow_q <= allow_d;
        mask_q  <= mask_d;
      end
    end

    // Only pm_q[k][j] with j < k is stored; pm_q[j][k] is its complement.
    assign above_g = fast_above(grant_u);
    for (genvar k = 0; k < NI; k++) begin : gen_pm_k
      for (genvar j = 0; j < NI; j++) begin : gen_pm_j
        if (j == k) begin : gen_self
          assign pm_q[k][j] = 1'b0;
        end else if (j < k) begin : gen_pm
          logic pm_bit_q;
          always_ff @(posedge clk_i or negedge rst_ni) begin : proc_pm
            if (!rst_ni) begin
              pm_bit_q <= 1'b1;
            end else if (fire_u) begin
              pm_bit_q <= above_g[j] | ~above_g[k];
            end
          end
          assign pm_q[k][j] = pm_bit_q;
        end else begin : gen_pm_mirror
          assign pm_q[k][j] = ~pm_q[j][k];
        end
      end
    end

    // Parallel reductions, stage 2: registered decision from the stage-1 view
    logic [NI-1:0] red_em_q, red_pick_q;
    logic          red_lsb_en_q, red_lsb_q;

    // SelectAW and its LsbAnd beats form one request. Retain the same
    // participating ports through bubbles, until the group sends last.
    if (EnLsbAnd) begin : gen_red_owner
      always_ff @(posedge clk_i or negedge rst_ni) begin : proc_owner
        if (!rst_ni) begin
          red_owner_q <= '0;
        end else if (red_take && arb_ready[o]) begin
          red_owner_q <= (|(red_pick_q & head_last)) ? '0 : red_em_q;
        end
      end
    end else begin : gen_no_red_owner
      assign red_owner_q = '0;
    end

    if (EnRed) begin : gen_red
      logic [NI-1:0] cand_r, red_ok, sel_new, em_new, pick_new;
      logic [3:0]    op_new;
      logic          has_slv_new, lsb_new;

      for (genvar i = 0; i < NI; i++) begin : gen_cand_r
        assign cand_r[i] = s1_v_q[i] & s1_rmr_q[i][o];
        assign red_ok[i] = cand_r[i] & s1_em_q[i][i] &
                           ((~|red_owner_q) | (red_owner_q == s1_em_q[i])) &
                           (&(~s1_em_q[i] | (cand_r & s1_match_q[i])));
      end
      assign sel_new = fast_lsb(red_ok);

      always_comb begin : proc_new
        em_new      = '0;
        op_new      = '0;
        pick_new    = '0;
        has_slv_new = 1'b0;
        lsb_new     = 1'b0;
        for (int unsigned i = 0; i < NI; i++) begin
          if (sel_new[i]) begin
            em_new      |= s1_em_q[i];
            op_new      |= s1_op_q[i];
            pick_new    |= s1_pick_q[i];
            has_slv_new |= s1_has_slv_q[i];
            lsb_new     |= s1_lsb_q[i];
          end
        end
      end
      always_ff @(posedge clk_i or negedge rst_ni) begin : proc_red_state
        if (!rst_ni) begin
          red_v_q      <= 1'b0;
          red_em_q     <= '0;
          red_pick_q   <= '0;
          red_lsb_en_q <= 1'b0;
          red_lsb_q    <= 1'b0;
        end else if (!red_v_q) begin
          red_v_q      <= |red_ok;
          red_em_q     <= em_new;
          red_pick_q   <= ((op_new == CollectB) && has_slv_new) ? pick_new : sel_new;
          red_lsb_en_q <= EnLsbAnd && (op_new == LsbAnd);
          red_lsb_q    <= lsb_new;
        end else if (arb_ready[o] && red_take) begin
          red_v_q      <= 1'b0;
        end
      end
    end else begin : gen_no_red
      assign red_v_q      = 1'b0;
      assign red_em_q     = '0;
      assign red_pick_q   = '0;
      assign red_lsb_en_q = 1'b0;
      assign red_lsb_q    = 1'b0;
    end

    // Output selection. The (high-fanout) crossbar select is recomputed per
    // group of bits by a kept module, so every select net has a small fanout.
    assign out_valid[o] = red_take | valid_u;

    for (genvar g = 0; g < NumXbarGroups; g++) begin : gen_xbar
      localparam int unsigned Lo = g * XbarGroupBits;
      localparam int unsigned Hi = ((g + 1) * XbarGroupBits < FlitBits) ?
                                   (g + 1) * XbarGroupBits - 1 : FlitBits - 1;
      logic [NI-1:0]       osel_g;
      logic [Hi-Lo:0]      mux_g;
      floo_user_xbar_sel #(
        .NumIn ( NI )
      ) i_sel (
        .cand_i    ( cand_u     ),
        .prio_i    ( pm_q       ),
        .red_i     ( red_take   ),
        .red_sel_i ( red_pick_q ),
        .sel_o     ( osel_g     )
      );
      always_comb begin : proc_mux
        mux_g = '0;
        for (int unsigned i = 0; i < NI; i++) begin
          mux_g |= {(Hi-Lo+1){osel_g[i]}} & hf_bits[i][Hi:Lo];
        end
      end
      assign mux_bits[o][Hi:Lo] = mux_g;
    end

    // LsbAnd: replace the data LSB of the forwarded W flit
    always_comb begin : proc_out_data
      out_data[o] = flit_t'(mux_bits[o]);
      if (EnLsbAnd && red_take && red_lsb_en_q)
        out_data[o] = fast_insert_w_lsb(flit_t'(mux_bits[o]), red_lsb_q);
    end

    for (genvar i = 0; i < NI; i++) begin : gen_mready
      assign mready[o][i] = arb_ready[o] & (red_take ? red_em_q[i] : grant_u[i]);
    end

    // Output stage
    if (OutDepth == 0) begin : gen_no_out_reg
      assign arb_ready[o] = ready_i[o];
      assign valid_o[o]   = out_valid[o];
      assign data_o[o]    = out_data[o];
    end else if (OutDepth == 1) begin : gen_out_reg
      // Single register with registered ready towards the switch. The data
      // enables come from per-group copies of the free flag.
      logic                full_q;
      logic [FlitBits-1:0] data_q, data_d;
      assign data_d       = out_data[o];
      assign arb_ready[o] = ~full_q;
      always_ff @(posedge clk_i or negedge rst_ni) begin : proc_full
        if (!rst_ni) begin
          full_q <= 1'b0;
        end else begin
          full_q <= full_q ? ~ready_i[o] : out_valid[o];
        end
      end
      for (genvar g = 0; g < NumGroups; g++) begin : gen_group
        localparam int unsigned Lo = g * GroupBits;
        localparam int unsigned Hi = ((g + 1) * GroupBits < FlitBits) ?
                                     (g + 1) * GroupBits - 1 : FlitBits - 1;
        logic free_q;
        always_ff @(posedge clk_i or negedge rst_ni) begin : proc_free
          if (!rst_ni) begin
            free_q <= 1'b1;
          end else begin
            free_q <= free_q ? ~out_valid[o] : ready_i[o];
          end
        end
        always_ff @(posedge clk_i) begin : proc_data
          if (free_q) data_q[Hi:Lo] <= data_d[Hi:Lo];
        end
      end
      assign valid_o[o] = full_q;
      assign data_o[o]  = flit_t'(data_q);
    end else begin : gen_out_fifo
      // Two-entry circular output buffer with registered ready towards the
      // switch. Both entries load from the crossbar with registered per-group
      // enables; the link is driven through a per-group read multiplexer.
      // The late downstream ready only updates pointer and flag copies.
      logic                full_q, empty_q, vld_q, push, opop;
      logic [FlitBits-1:0] xbar, e0_q, e1_q, head_data;

      assign arb_ready[o] = ~full_q;
      assign push         = out_valid[o] & ~full_q;
      assign opop         = ready_i[o] & ~empty_q;
      assign xbar         = out_data[o];

      always_ff @(posedge clk_i or negedge rst_ni) begin : proc_flags
        if (!rst_ni) begin
          full_q  <= 1'b0;
          empty_q <= 1'b1;
          vld_q   <= 1'b0;
        end else if (push != opop) begin
          full_q  <= push & ~empty_q;
          empty_q <= opop & ~full_q;
          vld_q   <= ~(opop & ~full_q);
        end
      end

      for (genvar g = 0; g < NumGroups; g++) begin : gen_group
        localparam int unsigned Lo = g * GroupBits;
        localparam int unsigned Hi = ((g + 1) * GroupBits < FlitBits) ?
                                     (g + 1) * GroupBits - 1 : FlitBits - 1;
        // Per-group copies of write pointer, full flag and read pointer
        logic wr_g_q, full_g_q, rd_g_q;
        always_ff @(posedge clk_i or negedge rst_ni) begin : proc_copy
          if (!rst_ni) begin
            wr_g_q   <= 1'b0;
            full_g_q <= 1'b0;
            rd_g_q   <= 1'b0;
          end else begin
            if (push) wr_g_q <= ~wr_g_q;
            if (opop) rd_g_q <= ~rd_g_q;
            if (push != opop) full_g_q <= push & ~empty_q;
            else              full_g_q <= full_g_q;
          end
        end
        always_ff @(posedge clk_i) begin : proc_entries
          if (~full_g_q & ~wr_g_q) e0_q[Hi:Lo] <= xbar[Hi:Lo];
          if (~full_g_q &  wr_g_q) e1_q[Hi:Lo] <= xbar[Hi:Lo];
        end
        assign head_data[Hi:Lo] = rd_g_q ? e1_q[Hi:Lo] : e0_q[Hi:Lo];
      end

      assign valid_o[o] = vld_q;
      assign data_o[o]  = flit_t'(head_data);
    end
  end

endmodule

/// Crossbar select of one output for one group of bits, kept as its own
/// hierarchy level so that it is replicated per group (bounded fanout).
(* keep_hierarchy *)
module floo_user_xbar_sel #(
  parameter int unsigned NumIn = 5
) (
  input  logic [NumIn-1:0]            cand_i,
  input  logic [NumIn-1:0][NumIn-1:0] prio_i,
  input  logic                        red_i,
  input  logic [NumIn-1:0]            red_sel_i,
  output logic [NumIn-1:0]            sel_o
);
  for (genvar k = 0; k < NumIn; k++) begin : gen_sel
    assign sel_o[k] = red_i ? red_sel_i[k] : (cand_i[k] & ~|(cand_i & prio_i[k]));
  end
endmodule


/// Reference implementation (original FlooNoC router), used for all
/// configurations not covered by `floo_user_fast_router`.
module floo_user_router_ref
  import floo_pkg::*;
#(
  /// Number of ports
  parameter int unsigned NumRoutes            = 0,
  /// More fine-grained control over number of input ports
  parameter int unsigned NumInput             = NumRoutes,
  /// More fine-grained control over number of output ports
  parameter int unsigned NumOutput            = NumRoutes,
  /// Number of virtual channels
  parameter int unsigned NumVirtChannels      = 0,
  /// Number of physical channels
  parameter int unsigned NumPhysChannels      = 1,
  /// Depth of input FIFOs
  parameter int unsigned InFifoDepth          = 0,
  /// Depth of output FIFOs
  parameter int unsigned OutFifoDepth         = 0,
  /// Routing algorithm
  parameter route_algo_e RouteAlgo            = IdTable,
  /// Parameters, only used for ID-based and XY routing
  parameter int unsigned IdWidth              = 0,
  parameter type         id_t                 = logic[IdWidth-1:0],
  /// Used for ID-based routing
  parameter int unsigned NumAddrRules         = 1,
  /// Configuration parameters for special network topologies
  /// Disables Y->X connections in XYRouting
  parameter bit          XYRouteOpt           = 1'b1,
  /// Disables loopback connections
  parameter bit          NoLoopback           = 1'b1,
  /// Select VC implementation
  parameter floo_pkg::vc_impl_e VcImpl        = floo_pkg::VcNaive,
  /// Parameter for the reduction configuration
  parameter collect_op_be_cfg_t CollectiveCfg    = CollectiveSupportDefaultCfg,
  parameter reduction_cfg_t     RedCfg           = '0,
  /// AXI configurations
  parameter axi_cfg_t    AxiCfgOffload        = '0,
  parameter axi_cfg_t    AxiCfgParallel       = '0,
  /// Various types
  parameter type         addr_rule_t          = logic,
  parameter type         flit_t               = logic,
  parameter type         hdr_t                = logic,
  /// Offload reduction  interface
  parameter type red_req_t                     = logic,
  parameter type red_rsp_t                     = logic
) (
  input  logic                                       clk_i,
  input  logic                                       rst_ni,
  input  logic                                       test_enable_i,
  /// Only used for `XYRouting`, tie to '0 otherwise
  input  id_t                                        xy_id_i,
  /// Only used for `IdTable` routing, tie to '0 otherwise
  input  addr_rule_t [NumAddrRules-1:0]              id_route_map_i,
  /// Input channels
  input  logic  [NumInput-1:0][NumVirtChannels-1:0]  valid_i,
  output logic  [NumInput-1:0][NumVirtChannels-1:0]  ready_o,
  input  flit_t [NumInput-1:0][NumPhysChannels-1:0]  data_i,
  output logic  [NumInput-1:0][NumVirtChannels-1:0]  credit_o,
  /// Output channels
  output logic  [NumOutput-1:0][NumVirtChannels-1:0] valid_o,
  input  logic  [NumOutput-1:0][NumVirtChannels-1:0] ready_i,
  output flit_t [NumOutput-1:0][NumPhysChannels-1:0] data_o,
  input  logic  [NumOutput-1:0][NumVirtChannels-1:0] credit_i,
  /// Interface towards reduction offload unit
  output  red_req_t                 offload_req_o,
  input   red_rsp_t                 offload_rsp_i
);

  // TODO MICHAERO: assert NumPhysChannels <= NumVirtChannels

  // Generate some local parameters to understand which type of collective support
  // is required in the specific router instance
  localparam bit EnSequentialReduction = en_sequential_support(CollectiveCfg);
  localparam bit EnParallelReduction   = en_parallel_support(CollectiveCfg);
  localparam bit EnMultiCast = en_multicast_support(CollectiveCfg);
  localparam bit EnCollective = (EnSequentialReduction | EnParallelReduction | EnMultiCast);

  // When a offloadable reduction is dedected then the data will be brunched off infront
  // of the router crossbar. The reduction logic will reduce the incoming flits and deliver
  // a single flit instead. When finished the result will be merged as an extra port into
  // the output arbiter.
  // Generate local Number of routes
  localparam int unsigned LocalNumInputs = NumInput + EnSequentialReduction;
  localparam int unsigned NumParallelRedRoutes = (EnParallelReduction) ? NumInput : 0 ;

  // Generate the vars to handle the input of the router
  flit_t [NumInput-1:0][NumVirtChannels-1:0] in_data, in_routed_data;
  logic  [NumInput-1:0][NumVirtChannels-1:0] in_valid, in_ready;
  logic  [NumInput-1:0][NumVirtChannels-1:0][NumOutput-1:0] route_mask;

  // Credit generation for virtual channel support
  logic [NumInput-1:0][NumVirtChannels-1:0] credit_gnt_q, credit_gnt_d;

  // Signals to connect input only virtual channel 0 to offload reduction logic
  logic  [NumInput-1:0] red_offload_valid_in, red_offload_ready_in;
  flit_t [NumInput-1:0] red_offload_data_in;
  logic  [NumInput-1:0][NumOutput-1:0] red_offload_route_selected;
  logic  [NumInput-1:0][NumInput-1:0] red_offload_expected_in_route_loopback;

  // SIgnals top connect offload reduction logic to output virtual channel 0
  logic  [NumOutput-1:0] red_offload_valid_out, red_offload_ready_out;
  flit_t [NumOutput-1:0] red_offload_data_out;

  // Router input part
  for (genvar in = 0; in < NumInput; in++) begin : gen_input
    for (genvar v = 0; v < NumVirtChannels; v++) begin : gen_virt_input

      logic [cf_math_pkg::idx_width(NumPhysChannels)-1:0] in_p;
      if (NumPhysChannels == 1) begin : gen_single_phys
        assign in_p = '0;
      end else if (NumPhysChannels == NumVirtChannels) begin : gen_virt_eq_phys
        assign in_p = v;
      end else begin : gen_odd_phys
        $fatal(1, "unimplemented");
      end

      (* ungroup *)
      stream_fifo_optimal_wrap #(
        .Depth  ( InFifoDepth ),
        .type_t ( flit_t      )
      ) i_stream_fifo (
        .clk_i      ( clk_i         ),
        .rst_ni     ( rst_ni        ),
        .testmode_i ( test_enable_i ),
        .flush_i    ( 1'b0  ),
        .usage_o    (       ),
        .data_i     ( data_i  [in][in_p] ),
        .valid_i    ( valid_i [in][v]    ),
        .ready_o    ( ready_o [in][v]    ),
        .data_o     ( in_data [in][v]    ),
        .valid_o    ( in_valid[in][v]    ),
        .ready_i    ( in_ready[in][v]    )
      );

      floo_route_select #(
        .NumRoutes        ( NumOutput        ),
        .flit_t           ( flit_t           ),
        .RouteAlgo        ( RouteAlgo        ),
        .IdWidth          ( IdWidth          ),
        .id_t             ( id_t             ),
        .NumAddrRules     ( NumAddrRules     ),
        .addr_rule_t      ( addr_rule_t      ),
        .EnMultiCast      ( EnMultiCast      )
      ) i_route_select (
        .clk_i,
        .rst_ni,
        .test_enable_i,
        .xy_id_i        ( xy_id_i               ),
        .id_route_map_i ( id_route_map_i        ),
        .channel_i      ( in_data       [in][v] ),
        .valid_i        ( in_valid      [in][v] ),
        .ready_i        ( in_ready      [in][v] ),
        .channel_o      ( in_routed_data[in][v] ),
        .route_sel_o    ( route_mask    [in][v] ),
        .route_sel_id_o (                       )
      );

      // Credit count generation. Assign 1 upon any handshake
      if (VcImpl == floo_pkg::VcCredit) begin: gen_credit_support
        assign credit_o[in][v] = credit_gnt_q[in][v];
        assign credit_gnt_d[in][v] = in_valid[in][v] & in_ready[in][v];
        `FF(credit_gnt_q[in][v], credit_gnt_d[in][v], 1'b0);
      end else begin: gen_no_credit
        assign credit_o[in][v] = 1'b1;
      end
    end
  end


  // Var for the "normal" dataflow without any reduction
  logic  [NumInput-1:0][NumVirtChannels-1:0] cross_valid, cross_ready;

  // Vars to branch the reduction off the main path (No virtual channel support for reduction)
  logic  [NumInput-1:0][NumVirtChannels-1:0] red_valid_in, red_ready_in;
  logic  [NumInput-1:0][NumVirtChannels-1:0][NumOutput-1:0] red_route_selected;
  flit_t [NumInput-1:0][NumVirtChannels-1:0] red_data_in;

  // Vars for the data comming from the reduction
  logic  [NumOutput-1:0][NumVirtChannels-1:0] red_valid_out, red_ready_out;
  flit_t [NumOutput-1:0][NumVirtChannels-1:0] red_data_out;

  // Vars to separate reductions with only one member
  logic [NumInput-1:0][NumVirtChannels-1:0][NumInput-1:0] red_expected_in_route;
  logic [NumInput-1:0][NumVirtChannels-1:0][$clog2(NumInput):0] red_how_many_participants;
  logic [NumInput-1:0][NumVirtChannels-1:0] red_single_member, offload_reduction;

  // If we support offload reduction and a reduction is dedected then we split the signal and forward it to the reduction
  if(EnSequentialReduction) begin : gen_offload_reduction_demux
    for (genvar in = 0; in < NumInput; in++) begin : gen_input
      for (genvar v = 0; v < NumVirtChannels; v++) begin : gen_virt_input
        // Generate the mask for all inputs to determint if we have a reduction with only one member.
        // Any reduction with one member will be directly forwarded to its destination without reduction!
        floo_route_xymask #(
          .NumRoutes    (NumInput),
          .flit_t       (flit_t),
          .id_t         (id_t),
          .FwdMode      (0)
        ) i_gen_route_xymask (
          .channel_i    (in_routed_data[in][v]),
          .xy_id_i      (xy_id_i),
          .route_sel_o  (red_expected_in_route[in][v])
        );

        // onehot decoding of the input direction
        // bypass the reduction if only on  e input member is selected (if none is selected then bypass too [should never occure but to avoid deadlocks])
        popcount #(
          .INPUT_WIDTH (NumInput)
        ) i_red_list_counter (
          .data_i       (red_expected_in_route[in][v]),
          .popcount_o   (red_how_many_participants[in][v])
        );
        assign red_single_member[in][v] = (red_how_many_participants[in][v] <= 1);

        // Generate the handshaking
        // Outoput 0: unicast
        // Output 1: reduction
        assign offload_reduction[in][v] = (~red_single_member[in][v]) &
                            (is_seq_reduction_op(in_routed_data[in][v].hdr.collective_op));
        stream_demux #(
          .N_OUP              (2)
        ) i_stream_demux (
          .inp_valid_i        (in_valid[in][v]),
          .inp_ready_o        (in_ready[in][v]),
          .oup_sel_i          (offload_reduction[in][v]),
          .oup_valid_o        ({red_valid_in[in][v], cross_valid[in][v]}),
          .oup_ready_i        ({red_ready_in[in][v], cross_ready[in][v]})
        );
        // Assign the data
        assign red_data_in[in][v] = in_routed_data[in][v];
        assign red_route_selected[in][v] = route_mask[in][v];
      end
    end
  end else begin: gen_no_red_offload
    assign cross_valid = in_valid;
    assign in_ready = cross_ready;
    assign red_valid_in = '0;
    assign red_data_in = '0;
    assign red_route_selected = '0;
    assign red_expected_in_route = '0;
  end

  // TODO(lleone): For the moment we don't support reduction with only one virtual channel.
  // This requirement could be relaxed in the future if the wide req router is split between
  // AR/W and R channels.
  // To have reduction support, VC0 must be used for the reduction traffic

  // Reduction logic
  if(EnSequentialReduction) begin : gen_reduction_logic
    for (genvar in = 0; in < NumInput; in++) begin: gen_vc_reduction
        assign red_offload_valid_in[in] = red_valid_in[in][0];
        assign red_ready_in[in][0]      = red_offload_ready_in[in];
        assign red_offload_data_in[in]  = red_data_in[in][0];
        assign red_offload_route_selected[in]   = red_route_selected[in][0];
        assign red_offload_expected_in_route_loopback[in] = red_expected_in_route[in][0];
    end
    if (NumVirtChannels > 1) begin: gen_vc_red_ready_tied
      for (genvar in = 0; in < NumInput; in++) begin: gen_vc1_tied
        assign red_ready_in[in][1]  = '0; // Tied to zero the ready from offload unit to VC1
      end
    end

    typedef logic [AxiCfgOffload.DataWidth-1:0] RdData_t;
    floo_reduction_unit #(
      .NumInputs                  (NumInput),
      .NumOutputs                 (NumOutput),
      .flit_t                     (flit_t),
      .hdr_t                      (hdr_t),
      .id_t                       (id_t),
      .reduction_data_t           (RdData_t),
      .RedCfg                     (RedCfg),
      .AxiCfg                     (AxiCfgOffload)
    ) i_reduction_unit (
      .clk_i                      (clk_i),
      .rst_ni                     (rst_ni),
      .xy_id_i                    (xy_id_i),
      .valid_i                    (red_offload_valid_in),
      .ready_o                    (red_offload_ready_in),
      .data_i                     (red_offload_data_in),
      .routed_out_mask_i          (red_offload_route_selected),
      .in_mask_i                  (red_offload_expected_in_route_loopback),
      .valid_o                    (red_offload_valid_out),
      .ready_i                    (red_offload_ready_out),
      .data_o                     (red_offload_data_out),
      .operation_o                (offload_req_o.req.op),
      .operand1_o                 (offload_req_o.req.operand1),
      .operand2_o                 (offload_req_o.req.operand2),
      .operands_valid_o           (offload_req_o.valid),
      .operands_ready_i           (offload_rsp_i.ready),
      .result_i                   (offload_rsp_i.rsp.result),
      .result_valid_i             (offload_rsp_i.valid),
      .result_ready_o             (offload_req_o.ready)
    );

    for (genvar out = 0; out < NumOutput; out++) begin : gen_output_virt_sel
      // Data path
      assign red_data_out[out][0] = red_offload_data_out[out];
      assign red_valid_out[out][0] = red_offload_valid_out[out];
      assign red_offload_ready_out[out] = red_ready_out[out][0];
    end

    // Tie down all unused signals
    if(NumVirtChannels > 1) begin: gen_vc_red_val_tied
      for (genvar out = 0; out < NumOutput; out++) begin: gen_out
        assign red_data_out[out][1] = '0;
        assign red_valid_out[out][1] = '0;
      end
    end
  end else begin: gen_red_tied
    assign red_offload_valid_in = '0;
    assign red_offload_ready_in = '0;
    assign red_offload_data_in = '0;
    assign red_offload_route_selected = '0;
    assign red_offload_expected_in_route_loopback = '0;
    assign red_offload_valid_out = '0;
    assign red_offload_ready_out = '0;
    assign red_offload_data_out = '0;
    assign red_data_out = '0;
    assign red_valid_out = '0;
    assign offload_req_op_o = '0;
    assign offload_req_operand1_o = '0;
    assign offload_req_operand2_o = '0;
    assign offload_req_valid_o = '0;
    assign offload_resp_ready_o = '0;
  end

  // Normal crossbar between all in / out routes
  logic [NumOutput-1:0][NumVirtChannels-1:0][NumInput-1:0] masked_valid, masked_ready;
  logic [NumInput-1:0][NumVirtChannels-1:0][NumOutput-1:0] masked_valid_transposed;
  logic [NumInput-1:0][NumVirtChannels-1:0][NumOutput-1:0] masked_ready_transposed;
  logic [NumInput-1:0][NumVirtChannels-1:0][NumOutput-1:0] past_handshakes_q, past_handshakes_d;
  logic [NumInput-1:0][NumVirtChannels-1:0][NumOutput-1:0] current_handshakes, all_handshakes;
  logic [NumInput-1:0][NumVirtChannels-1:0][NumOutput-1:0] ignore_routes, expected_handshakes;

  flit_t [NumOutput-1:0][NumVirtChannels-1:0][NumInput-1:0] masked_data;

  for (genvar in = 0; in < NumInput; in++) begin : gen_hs_input
    for (genvar v = 0; v < NumVirtChannels; v++) begin : gen_hs_virt
      for (genvar out = 0; out < NumOutput; out++) begin : gen_hs_output
        // In case of loopback connections (to itself) and Y->X connections in XYRouting,
        // we tie the handshake & data signals to 0, to optimize them away during synthesis
        if((NoLoopback && (in == out)) ||
           ((RouteAlgo == XYRouting) && XYRouteOpt &&
            (in == South || in == North) && (out == East || out == West)))
        begin : gen_no_conn
          assign masked_ready_transposed[in][v][out] = '0;
          assign masked_valid[out][v][in]     = '0;
          assign masked_data[out][v][in]      = '0;
        end else begin : gen_conn
          assign masked_ready_transposed[in][v][out] = masked_ready[out][v][in];
          assign masked_valid[out][v][in]     = cross_valid[in][v] & route_mask[in][v][out] &
                                                (!EnMultiCast || ~past_handshakes_q[in][v][out]);
          assign masked_data[out][v][in]      = in_routed_data[in][v];
        end
        assign masked_valid_transposed[in][v][out] = masked_valid[out][v][in];
      end
      if (!EnMultiCast) begin : gen_unicast
        assign cross_ready[in][v] = |(masked_ready_transposed[in][v] & route_mask[in][v]);
      end else begin : gen_multicast
        // In the case of multicast transactions, each destination can assert the ready signal
        // independently and potentially at different clock cycles. This logic ensures that
        // the upstream sender is only acknowledged when all selected downstream destinations
        // have successfully completed their handshake (valid & ready).
        //
        // Handshake received in current cycle
        assign current_handshakes[in][v] = masked_valid_transposed[in][v] &
                                           masked_ready_transposed[in][v];
        // Handhsake received in previous cycles
        assign past_handshakes_d[in][v] = (cross_ready[in][v] & cross_valid[in][v]) ? '0 :
                                            (past_handshakes_q[in][v] | current_handshakes[in][v]);
        // History of handshake received (past + present)
        assign all_handshakes[in][v] = past_handshakes_q[in][v] | current_handshakes[in][v];

        // Handshake are excepeted on all selected routes except the loopback
        assign ignore_routes[in][v] = NoLoopback ? (1 << in) : '0;
        assign expected_handshakes[in][v] = route_mask[in][v] & ~ignore_routes[in][v];

        // Send ready upstream only when all expected downstream handhsalkes have been received
        assign cross_ready[in][v] = &(all_handshakes[in][v] | ~expected_handshakes[in][v]);
      end
    end
  end

  // TODO (lleone): Move the folloiwng FF inside the multicast
  `FF(past_handshakes_q, past_handshakes_d, '0)

  // We merge the data from the reduction module as an additional input of our output arbiter.
  logic [NumOutput-1:0][NumVirtChannels-1:0][LocalNumInputs-1:0] merged_valid, merged_ready;
  flit_t [NumOutput-1:0][NumVirtChannels-1:0][LocalNumInputs-1:0] merged_data;

  if(EnSequentialReduction) begin : gen_assign_data_output
    for (genvar v = 0; v < NumVirtChannels; v++) begin : gen_con_virt
      for (genvar out = 0; out < NumOutput; out++) begin : gen_con_output
        assign merged_data[out][v] = {red_data_out[out][v], masked_data[out][v]};
        assign merged_valid[out][v] = {red_valid_out[out][v], masked_valid[out][v]};
        assign masked_ready[out][v] = merged_ready[out][v][LocalNumInputs-2:0];
        assign red_ready_out[out][v] = merged_ready[out][v][LocalNumInputs-1];
      end
    end
  end else begin: gen_byp_mask
    assign merged_data = masked_data;
    assign merged_valid = masked_valid;
    assign masked_ready = merged_ready;
  end

  // Vars to handle the output of the arbiter and the optinal fifos
  flit_t [NumOutput-1:0][NumVirtChannels-1:0] out_data, out_buffered_data;
  logic  [NumOutput-1:0][NumVirtChannels-1:0] out_valid, out_ready;
  logic  [NumOutput-1:0][NumVirtChannels-1:0] out_buffered_valid, out_buffered_ready;

  for (genvar out = 0; out < NumOutput; out++) begin : gen_output

    // arbitrate input fifos per virtual channel
    for (genvar v = 0; v < NumVirtChannels; v++) begin : gen_virt_output
      // Output arbiter
      floo_output_arbiter #(
        .NumRoutes            ( LocalNumInputs            ),
        .NumParallelRedRoutes ( NumParallelRedRoutes      ),
        .CollectOpCfg         ( CollectiveCfg             ),
        .flit_t               ( flit_t                    ),
        .hdr_t                ( hdr_t                     ),
        .id_t                 ( id_t                      ),
        .AxiCfg               ( AxiCfgParallel            )
      ) i_output_arbiter (
        .clk_i,
        .rst_ni,

        .valid_i  ( merged_valid[out][v] ),
        .ready_o  ( merged_ready[out][v] ),
        .data_i   ( merged_data [out][v] ),
        .xy_id_i  ( xy_id_i              ),

        .valid_o ( out_valid[out][v] ),
        .ready_i ( out_ready[out][v] ),
        .data_o  ( out_data [out][v] )
      );

      if (OutFifoDepth > 0) begin : gen_out_fifo
        (* ungroup *)
        stream_fifo_optimal_wrap #(
          .Depth  ( OutFifoDepth  ),
          .type_t ( flit_t        )
        ) i_stream_fifo (
          .clk_i      ( clk_i         ),
          .rst_ni     ( rst_ni        ),
          .testmode_i ( test_enable_i ),
          .flush_i    ( 1'b0          ),
          .usage_o    (               ),
          .data_i     ( out_data          [out][v] ),
          .valid_i    ( out_valid         [out][v] ),
          .ready_o    ( out_ready         [out][v] ),
          .data_o     ( out_buffered_data [out][v] ),
          .valid_o    ( out_buffered_valid[out][v] ),
          .ready_i    ( out_buffered_ready[out][v] )
        );
      end else begin : gen_no_out_fifo
        assign out_buffered_data [out][v] = out_data          [out][v];
        assign out_buffered_valid[out][v] = out_valid         [out][v];
        assign out_ready         [out][v] = out_buffered_ready[out][v];
      end
    end

    // At the end point, we cannot make valid dependent on ready.
    // However, this is the case in the `floo_vc_arbiter`.
    // For this reason, there must be cuts at the input of the endpoint.
    floo_vc_arbiter #(
      .NumVirtChannels  ( NumVirtChannels  ),
      .flit_t           ( flit_t           ),
      .NumPhysChannels  ( NumPhysChannels  ),
      .VcImpl ( VcImpl )
    ) i_vc_arbiter (
      .clk_i,
      .rst_ni,
      .valid_i  ( out_buffered_valid[out] ),
      .ready_o  ( out_buffered_ready[out] ),
      .data_i   ( out_buffered_data [out] ),
      .ready_i  ( ready_i  [out] ),
      .valid_o  ( valid_o  [out] ),
      .data_o   ( data_o   [out] ),
      .credit_i ( credit_i[out] )
    );
  end

  if (VcImpl != VcPreemptValid) begin: gen_stbl_valin_assert
    for (genvar i = 0; i < NumInput; i++) begin : gen_input_assert
      for (genvar v = 0; v < NumVirtChannels; v++) begin : gen_virt_assert
        // Assert that the input data is stable when valid is asserted
        // `ASSERT(StableDataIn, valid_i[i][v] && !ready_o[i][v] |=> $stable(data_i[i][v]))
        // Assert that valid is stable when ready is not asserted
        `ASSERT(StableValidIn, valid_i[i][v] && !ready_o[i][v] |=> $stable(valid_i[i][v]))
      end
    end
  end

  if (VcImpl != VcPreemptValid) begin: gen_stbl_valout_assert
    for (genvar o = 0; o < NumOutput; o++) begin : gen_output_assert
      for (genvar v = 0; v < NumVirtChannels; v++) begin : gen_virt_assert
        // Assert that the input data is stable when valid is asserted
        // `ASSERT(StableDataOut, valid_o[o][v] && !ready_i[o][v] |=> $stable(data_o[o][v]))
        // Assert that valid is stable when ready is not asserted
        `ASSERT(StableValidOut, valid_o[o][v] && !ready_i[o][v] |=> $stable(valid_o[o][v]))
      end
    end
  end

  // If XYRouting optimization is enabled, assert that not Y->X routing occurs
  if ((RouteAlgo == XYRouting) && XYRouteOpt) begin : gen_xy_opt_assert
    for (genvar v = 0; v < NumVirtChannels; v++) begin : gen_virt
      `ASSERT(XYDirectionNotAllowed,
          !(in_valid[South][v] && route_mask[South][v][East]) &&
          !(in_valid[South][v] && route_mask[South][v][West]) &&
          !(in_valid[North][v] && route_mask[North][v][East]) &&
          !(in_valid[North][v] && route_mask[North][v][West]))
    end
  end

  // If `NoLoopback` is enabled, assert that no loopback occurs
  if (NoLoopback) begin: gen_no_loopback_assert
    for (genvar in = 0; in < NumInput; in++) begin : gen_input
      for (genvar v = 0; v < NumVirtChannels; v++) begin : gen_virt
        `ASSERT(NoLoopback, !(in_valid[in][v] && route_mask[in][v][in] &&
                            (in_data[in][v].hdr.collective_op == Unicast)))
      end
    end
  end

  // If you have offload reduction and more than one virtual channel,
  // the reduction traffic must arrive from Virtual Channel 0
  if (EnSequentialReduction && (NumVirtChannels > 1)) begin: gen_vc_red
    for (genvar in = 0; in < NumInput; in++) begin: gen_red_vc_idx_assert
        `ASSERT(CollOpReceivedOnWrongVirtChannel, !red_valid_in[in][1])
    end
  end

  // Multicast is currently only supported for `XYRouting`
  `ASSERT_INIT(NoMultiCastSupport, !(EnMultiCast && RouteAlgo != XYRouting))
  // We only support symmetrical configuration for the FP reduction
  `ASSERT_INIT(NoSymConfig, !(EnSequentialReduction && (NumInput != NumOutput)))
  // We can not support collective without loopback active
  `ASSERT_INIT(SupportLoopback, !(EnCollective && NoLoopback))

endmodule
