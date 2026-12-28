// QC-only 128/256-bit NoC interface adaptation. The original Snitch cluster,
// DMA, DCA lanes, memories and software retain their 512-bit configuration.
// Use the pinned PULP AXI converter on both sides of the original chimney.
// Keep the original ID and collective user fields; only data/strobe widths
// differ at this boundary. This file is inserted inside cluster_tile.
typedef logic [floo_gwaihir_noc_pkg::AxiCfgW.DataWidth-1:0] task_noc_data_t;
typedef logic [floo_gwaihir_noc_pkg::AxiCfgW.DataWidth/8-1:0] task_noc_strb_t;
`AXI_TYPEDEF_ALL(task_noc_wide_out, snitch_cluster_pkg::addr_t,
  snitch_cluster_pkg::wide_out_id_t, task_noc_data_t, task_noc_strb_t,
  snitch_cluster_pkg::user_dma_t)
`AXI_TYPEDEF_ALL(task_noc_wide_in, snitch_cluster_pkg::addr_t,
  snitch_cluster_pkg::wide_in_id_t, task_noc_data_t, task_noc_strb_t,
  snitch_cluster_pkg::user_dma_t)

task_noc_wide_out_req_t task_noc_wide_out_req;
task_noc_wide_out_resp_t task_noc_wide_out_rsp;
task_noc_wide_in_req_t task_noc_wide_in_req;
task_noc_wide_in_resp_t task_noc_wide_in_rsp;

initial begin
  assert (snitch_cluster_pkg::WideDataWidth == 512);
  assert (floo_gwaihir_noc_pkg::AxiCfgW.DataWidth inside {128, 256});
end

axi_dw_converter #(
  // Match the original DMA AXI request FIFO depth in cfg/snitch_cluster.json.
  .AxiMaxReads (24),
  .AxiSlvPortDataWidth (snitch_cluster_pkg::WideDataWidth),
  .AxiMstPortDataWidth (floo_gwaihir_noc_pkg::AxiCfgW.DataWidth),
  .AxiAddrWidth (snitch_cluster_pkg::AddrWidth),
  .AxiIdWidth (snitch_cluster_pkg::WideIdWidthOut),
  .aw_chan_t (snitch_cluster_pkg::wide_out_aw_chan_t),
  .mst_w_chan_t (task_noc_wide_out_w_chan_t),
  .slv_w_chan_t (snitch_cluster_pkg::wide_out_w_chan_t),
  .b_chan_t (snitch_cluster_pkg::wide_out_b_chan_t),
  .ar_chan_t (snitch_cluster_pkg::wide_out_ar_chan_t),
  .mst_r_chan_t (task_noc_wide_out_r_chan_t),
  .slv_r_chan_t (snitch_cluster_pkg::wide_out_r_chan_t),
  .axi_mst_req_t (task_noc_wide_out_req_t),
  .axi_mst_resp_t (task_noc_wide_out_resp_t),
  .axi_slv_req_t (snitch_cluster_pkg::wide_out_req_t),
  .axi_slv_resp_t (snitch_cluster_pkg::wide_out_resp_t)
) i_task_noc_downsizer (
  .clk_i (tile_clk), .rst_ni (tile_rst_n),
  .slv_req_i (cluster_wide_out_req), .slv_resp_o (cluster_wide_out_rsp),
  .mst_req_o (task_noc_wide_out_req), .mst_resp_i (task_noc_wide_out_rsp)
);

axi_dw_converter #(
  .AxiMaxReads (24),
  .AxiSlvPortDataWidth (floo_gwaihir_noc_pkg::AxiCfgW.DataWidth),
  .AxiMstPortDataWidth (snitch_cluster_pkg::WideDataWidth),
  .AxiAddrWidth (snitch_cluster_pkg::AddrWidth),
  .AxiIdWidth (snitch_cluster_pkg::WideIdWidthIn),
  .aw_chan_t (snitch_cluster_pkg::wide_in_aw_chan_t),
  .mst_w_chan_t (snitch_cluster_pkg::wide_in_w_chan_t),
  .slv_w_chan_t (task_noc_wide_in_w_chan_t),
  .b_chan_t (snitch_cluster_pkg::wide_in_b_chan_t),
  .ar_chan_t (snitch_cluster_pkg::wide_in_ar_chan_t),
  .mst_r_chan_t (snitch_cluster_pkg::wide_in_r_chan_t),
  .slv_r_chan_t (task_noc_wide_in_r_chan_t),
  .axi_mst_req_t (snitch_cluster_pkg::wide_in_req_t),
  .axi_mst_resp_t (snitch_cluster_pkg::wide_in_resp_t),
  .axi_slv_req_t (task_noc_wide_in_req_t),
  .axi_slv_resp_t (task_noc_wide_in_resp_t)
) i_task_noc_upsizer (
  .clk_i (tile_clk), .rst_ni (tile_rst_n),
  .slv_req_i (task_noc_wide_in_req), .slv_resp_o (task_noc_wide_in_rsp),
  .mst_req_o (cluster_wide_in_req), .mst_resp_i (cluster_wide_in_rsp)
);
