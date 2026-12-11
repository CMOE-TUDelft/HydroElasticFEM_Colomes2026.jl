#=
tables_common.jl — Helpers shared by the verification summary scripts:
reading processed data and writing CSV summaries.

Included by the per-test scripts V*.jl and by the S6_1_*_tables.jl scripts of the
four subsubsection folders. It defines no tables itself.

Sources read by the helpers:
  - data/exp_pro/<script folder>/<id>/checks.csv (name, kind, value, tolerance, passed), aggregated
    over the cases named by a regular expression, and other CSV files of
    data/exp_pro/<script folder>/<id>/. A pattern that matches no check is an error, so a renamed
    check cannot silently drop a table cell;
  - the `@with_kw struct <Module>Params` defaults in src/ (function `P`).
=#

const _VERIF_TABLES_COMMON = true

using Printf
using CSV
using DataFrames

const REPO = normpath(joinpath(@__DIR__, "..", "..", ".."))
include(joinpath(REPO, "scripts", "section_paths.jl"))   # test_datadir: data/exp_pro/<section of the run>/<run>/
const SRC = joinpath(REPO, "src")
"Output folder for a convergence figure."
plots_dir(dir) = joinpath(REPO, "plots", relpath(dir, joinpath(REPO, "scripts")))
"Output folder of a script in `dir`: data/exp_pro/ mirrors scripts/."
summary_dir(dir) = joinpath(REPO, "data", "exp_pro", relpath(dir, joinpath(REPO, "scripts")))

# ─── Reading ───────────────────────────────────────────────────────────────────

"Split one CSV line, honouring double quotes."
function splitcsv(line::AbstractString)
    out = String[]; buf = IOBuffer(); q = false
    for c in line
        if c == '"'
            q = !q
        elseif c == ',' && !q
            push!(out, String(take!(buf)))
        else
            print(buf, c)
        end
    end
    push!(out, String(take!(buf)))
    return out
end

"Rows of data/exp_pro/<script folder>/<id>/<file> as Dicts column → string."
function table(id, file)
    lines = filter(!isempty, readlines(joinpath(test_datadir(REPO, "exp_pro", id), file)))
    head = splitcsv(lines[1])
    return [Dict(zip(head, splitcsv(l))) for l in lines[2:end]]
end

num(s) = (x = tryparse(Float64, s); x === nothing ? NaN : x)

"Values of the checks of test `id` whose name matches `pat`."
function checks(id, pat::Regex)
    v = [num(r["value"]) for r in table(id, "checks.csv") if occursin(pat, r["name"])]
    isempty(v) && error("$(id): no check matches $(pat)")
    return v
end
cmax(id, pat) = maximum(abs, checks(id, pat))
cmin(id, pat) = minimum(abs, checks(id, pat))
crange(id, pat) = extrema(checks(id, pat))

"Values of column `col` of a data file, over the rows where every `where` predicate holds."
function dcol(id, file, col; where=Dict{String,Function}())
    v = [num(r[col]) for r in table(id, file) if all(f(num(r[k])) for (k, f) in where)]
    isempty(v) && error("$(id)/$(file): no row for $(col)")
    return v
end

"Values of column `col` over the rows of a data file for which `pred(row)` holds."
function dsel(id, file, col, pred)
    v = [num(r[col]) for r in table(id, file) if pred(r)]
    isempty(v) && error("$(id)/$(file): no row for $(col)")
    return v
end
isp3(r) = num(r["order"]) == 3

"Default of field `field` of the parameter struct in src/**/<file>.jl (the literal text)."
function P(file, field)
    paths = [joinpath(d, f) for (d, _, fs) in walkdir(SRC) for f in fs if f == file * ".jl"]
    length(paths) == 1 || error("$(file).jl: $(length(paths)) matches under src/")
    src = read(only(paths), String)
    m = match(Regex("\\n\\s*" * field * "::[^=\\n]+=\\s*([^#\\n]+)"), src)
    m === nothing && error("$(file): no default for $(field)")
    v = strip(m.captures[1])
    return occursin(r"^-?\d+\.0$", v) ? v[1:end-2] : v      # 10.0 → 10
end

# ─── Formatting ────────────────────────────────────────────────────────────────

"Error or residual, two significant digits; scientific below 1e-2."
function E(x)
    isfinite(x) || return "--"
    x == 0 && return "0"
    a = abs(x)
    a >= 1e-2 && return @sprintf("%.2g", x)
    return @sprintf("%.1e", x)
end
pct(x) = @sprintf("%.2g%%", 100x)
ord(x) = @sprintf("%.1f", x)
ordr((a, b)) = round(a; digits=1) == round(b; digits=1) ? ord(a) : @sprintf("%.1f--%.1f", a, b)
"""
Observed-order cell: the range of `rates`, or "floor" when the finest-mesh error is
below `FLOOR`, where extraction and round-off set the error and the order means nothing.
"""
obs(err, rates) = err < FLOOR ? "floor" : ordr(extrema(rates))
const FLOOR = 1e-6
"Observed order between two meshes of ratio `r`."
rate(e1, e2, r) = log(abs(e1 / e2)) / log(r)

# ─── Writers ───────────────────────────────────────────────────────────────────

function inputs_summary(columns, common)
    labels = [first.(c.rows) for c in columns]
    all(==(labels[1]), labels) || error("input rows differ between tests: $(labels)")
    df = DataFrame(test=String[], parameter=String[], value=String[])
    for column in columns
        for (label, value) in common
            push!(df, (column.head, label, value))
        end
        for (label, value) in column.rows
            push!(df, (column.head, label, value))
        end
    end
    return df
end

function results_summary(rows)
    df = DataFrame(test=String[], quantity=String[], reference=String[], error=String[], observed_order=String[])
    for r in rows
        r isa AbstractString || push!(df, r)
    end
    return df
end

"Output folder from `--out DIR` in `args` (default: `summary_dir(dir)`)."
function outdir(args, dir)
    i = findfirst(==("--out"), args)
    out = i === nothing ? summary_dir(dir) : abspath(args[i+1])
    mkpath(out)
    return out
end

function write_table(out, name, df)
    path = joinpath(out, name)
    CSV.write(path, df)
    println("wrote ", path)
end

"Print the input column and the result rows of one test (standalone run of a V*.jl)."
function show_test(column, rows)
    println("Inputs, column \"", column.head, "\":")
    for (lab, cell) in column.rows
        println("  ", rpad(lab, 40), " ", cell)
    end
    println("Results:")
    for r in rows
        println("  ", join(r[1:4], "  |  "))
    end
end
