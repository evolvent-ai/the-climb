#!/usr/bin/env julia

using HPRLP
using Random

# Versioned LP transport; numerical coefficients and seed derivations are independent of the header.
const INPUT_MAGIC = UInt8['L', 'P', 'I', 'N', '0', '0', '1', 0]
const OUTPUT_MAGIC = UInt8['L', 'P', 'O', 'U', '0', '0', '1', 0]

mutable struct RawLP
    arows::Vector{Int32}
    acols::Vector{Int32}
    avals::Vector{Float64}
    ncon::Int
    nvar::Int
    lcon::Vector{Float64}
    ucon::Vector{Float64}
    c::Vector{Float64}
    c0::Float64
    lvar::Vector{Float64}
    uvar::Vector{Float64}
end

function read_vector(io::IO, ::Type{T}, count::Integer) where {T}
    values = Vector{T}(undef, count)
    read!(io, values)
    return values
end

function read_problem(path::String)
    open(path, "r") do io
        read_vector(io, UInt8, 8) == INPUT_MAGIC || error("bad input magic")
        read(io, UInt32) == 1 || error("unsupported protocol version")
        read(io, UInt32) == 0 || error("reserved header field is nonzero")
        m = Int(read(io, UInt64))
        n = Int(read(io, UInt64))
        nnz_a = Int(read(io, UInt64))
        target = read(io, Float64)
        wall_cap = read(io, Float64)
        algorithm_seed = read(io, UInt64)
        m > 0 && n > 0 && nnz_a > 0 || error("empty LP")
        isfinite(target) && target > 0 || error("invalid target")
        isfinite(wall_cap) && wall_cap > 6 || error("invalid wall cap")

        row_ptr = read_vector(io, Int32, m + 1)
        columns = read_vector(io, Int32, nnz_a)
        values = read_vector(io, Float64, nnz_a)
        objective = read_vector(io, Float64, n)
        row_lower = read_vector(io, Float64, m)
        row_upper = read_vector(io, Float64, m)
        variable_lower = read_vector(io, Float64, n)
        variable_upper = read_vector(io, Float64, n)
        eof(io) || error("trailing input bytes")
        row_ptr[1] == 0 && row_ptr[end] == nnz_a || error("invalid CSR row pointer")

        rows = Vector{Int32}(undef, nnz_a)
        for row in 1:m
            first = Int(row_ptr[row]) + 1
            last = Int(row_ptr[row + 1])
            first <= last && fill!(view(rows, first:last), Int32(row))
        end
        columns .+= 1
        all((1 .<= columns) .& (columns .<= n)) || error("invalid CSR column")
        all(isfinite, values) || error("non-finite matrix value")
        Random.seed!(algorithm_seed)
        return (
            RawLP(
                rows,
                columns,
                values,
                m,
                n,
                row_lower,
                row_upper,
                objective,
                0.0,
                variable_lower,
                variable_upper,
            ),
            target,
            wall_cap,
        )
    end
end

function solve_problem(raw::RawLP, target::Float64, wall_cap::Float64)
    original_n = raw.nvar
    original_m = raw.ncon
    # HPRLP.formulation drops empty and completely free rows before it builds
    # the E/B/G/L row blocks. Reconstruct duals only for those active rows and
    # leave eliminated original rows at zero; otherwise a generated LP with an
    # empty row makes the adapter slice past result.y.
    row_has_nonzero = falses(original_m)
    row_has_nonzero[Int.(raw.arows)] .= true
    active = row_has_nonzero .& .!((raw.lcon .== -Inf) .& (raw.ucon .== Inf))
    idx_equal = findall(active .& (raw.lcon .== raw.ucon))
    idx_lower = findall(active .& isfinite.(raw.lcon) .& isinf.(raw.ucon))
    idx_upper = findall(active .& isinf.(raw.lcon) .& isfinite.(raw.ucon))
    idx_boxed = findall(active .& isfinite.(raw.lcon) .& isfinite.(raw.ucon))
    idx_boxed = setdiff(idx_boxed, idx_equal)

    standard = HPRLP.formulation(raw)
    params = HPRLP.HPRLP_parameters()
    # HPR measures original-coordinate residuals. Paired adapter studies support
    # a factor-of-two certificate margin; the C solver's postsolve mapping is
    # different and does not justify making HPR solve fifty times more tightly.
    params.stoptol = target * 0.5
    # The common parent enforces the end-to-end deadline, including startup,
    # scaling and serialization. Do not shorten this published method's solve
    # allowance by an arbitrary fraction. If it misses the parent deadline it
    # receives zero credit, exactly like every other solver.
    params.time_limit = wall_cap
    params.device_number = 0
    params.use_gpu = true
    params.warm_up = false
    result = HPRLP.run_Abc(
        standard.A,
        standard.b,
        standard.c,
        standard.l,
        standard.u,
        standard.m1,
        standard.obj_constant,
        params,
    )

    primal = result.x[1:original_n]
    reduced_cost = result.z[1:original_n]
    dual = zeros(Float64, original_m)
    offset = 0
    for indices in (idx_equal, idx_boxed, idx_lower)
        count = length(indices)
        dual[indices] .= result.y[offset + 1:offset + count]
        offset += count
    end
    count = length(idx_upper)
    dual[idx_upper] .= .-result.y[offset + 1:offset + count]
    offset += count
    offset == length(result.y) || error("dual reconstruction length mismatch")
    return primal, dual, reduced_cost, result.output_type
end

function write_solution(
    path::String,
    primal::Vector{Float64},
    dual::Vector{Float64},
    reduced_cost::Vector{Float64},
    status::String,
)
    all(isfinite, primal) || error("non-finite primal solution")
    all(isfinite, dual) || error("non-finite dual solution")
    all(isfinite, reduced_cost) || error("non-finite reduced cost")
    diagnostic = status == "OPTIMAL" ? UInt32(1) : UInt32(0)
    open(path, "w") do io
        write(io, OUTPUT_MAGIC)
        write(io, UInt32(1))
        write(io, diagnostic)
        write(io, UInt64(length(primal)))
        write(io, UInt64(length(dual)))
        write(io, primal)
        write(io, dual)
        write(io, reduced_cost)
    end
end

function main(input::String, output::String)
    raw, target, wall_cap = read_problem(input)
    primal, dual, reduced_cost, status = solve_problem(raw, target, wall_cap)
    write_solution(output, primal, dual, reduced_cost, status)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("usage: hpr_adapter.jl INPUT OUTPUT")
    main(ARGS[1], ARGS[2])
end
