#!/usr/bin/env bash
set -e -o pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/.." && pwd)"
benchmark="$script_dir/benchmark.json"
method='' output='' device='cuda:0' experiment='reproduce' mode='full' overlay=''
smoke=false dry_run=false report=false retry=false
datasets=() excluded=() ratios=() methods=()
die() { printf 'Recipe error: %s\n' "$*" >&2; exit 2; }
usage() {
    printf '%s\n' 'Usage: run_baseline.sh --method ID|all --output DIR [options]' \
        '  --device DEVICE       Default: cuda:0' \
        '  --experiment ID       Default: reproduce' \
        '  --mode full|lite      Default: full' \
        '  --datasets ID ...     Default: all 51 (Texas for smoke)' \
        '  --exclude-datasets ID ...  Omit selected datasets' \
        '  --ratios RATIO ...    Default: both ratios (50-25-25 for smoke)' \
        '  --config FILE         Merge local common/methods/search_spaces overrides' \
        '  --smoke --dry-run --report --retry-failures'
}
while [ "$#" -gt 0 ]; do
    case "$1" in
        --method|--output|--device|--experiment|--mode|--config)
            [ "$#" -ge 2 ] && [[ "$2" != --* ]] || die "$1 requires a value"
            case "$1" in
                --method) [ -z "$method" ] || die '--method may be supplied only once'; method="$2" ;;
                --output) output="$2" ;; --device) device="$2" ;; --experiment) experiment="$2" ;;
                --mode) mode="$2" ;; --config) overlay="$2" ;;
            esac
            shift 2 ;;
        --datasets|--exclude-datasets|--ratios)
            option="$1"; shift; count=0
            while [ "$#" -gt 0 ] && [[ "$1" != --* ]]; do
                case "$option" in
                    --datasets) datasets+=("$1") ;;
                    --exclude-datasets) excluded+=("$1") ;;
                    --ratios) ratios+=("$1") ;;
                esac
                count=$((count + 1)); shift
            done
            [ "$count" -gt 0 ] || die "$option requires at least one value" ;;
        --smoke) smoke=true; shift ;; --dry-run) dry_run=true; shift ;;
        --report) report=true; shift ;; --retry-failures) retry=true; shift ;;
        --help|-h) usage; exit 0 ;; *) die "Unknown option: $1" ;;
    esac
done
[ -n "$method" ] && [ -n "$output" ] || { usage >&2; die '--method and --output are required'; }
[[ "$mode" = full || "$mode" = lite ]] || die '--mode must be full or lite'
command -v jq >/dev/null || die 'jq is required'
if [ "$method" = all ]; then
    while IFS= read -r id; do methods+=("$id"); done < <(jq -r '.search_budgets | keys_unsorted[]' "$benchmark")
    budget="$(jq '[.search_budgets[]] | max' "$benchmark")"
else
    jq -e --arg method "$method" '.search_budgets | has($method)' "$benchmark" >/dev/null || die "Unknown method: $method"
    methods=("$method"); budget="$(jq -r --arg method "$method" '.search_budgets[$method]' "$benchmark")"
fi
if "$smoke"; then
    mode=lite; [ "$budget" -le 2 ] || budget=2
    [ "${#datasets[@]}" -gt 0 ] || datasets=(texas)
    [ "${#ratios[@]}" -gt 0 ] || ratios=(50-25-25)
fi
if [ "${#datasets[@]}" -eq 0 ]; then
    while IFS= read -r id; do datasets+=("$id"); done < <(jq -r '.datasets[]' "$benchmark")
fi
if [ "${#excluded[@]}" -gt 0 ]; then
    for skip in "${excluded[@]}"; do
        jq -e --arg id "$skip" '.datasets | index($id) != null' "$benchmark" >/dev/null || die "Unknown dataset: $skip"
        keep=()
        for id in "${datasets[@]}"; do
            if [ "$skip" != "$id" ]; then keep+=("$id"); fi
        done
        [ "${#keep[@]}" -lt "${#datasets[@]}" ] || die "Dataset not selected: $skip"
        datasets=("${keep[@]}")
    done
    [ "${#datasets[@]}" -gt 0 ] || die 'No datasets remain'
fi
if [ "${#ratios[@]}" -eq 0 ]; then
    while IFS= read -r ratio; do ratios+=("$ratio"); done < <(jq -r '.ratios[]' "$benchmark")
fi
selected="$(printf '%s\n' "${methods[@]}" | jq -R . | jq -s .)"
overlay_json='{}'
if [ -n "$overlay" ]; then
    overlay_json="$(jq -ce --argjson selected "$selected" '
        if type != "object" then error("Config must be an object") else . end
        | if (keys - ["common", "methods", "search_spaces"] | length) > 0 then error("Unknown config section") else . end
        | if any(to_entries[]; .value | type != "object") then error("Config sections must be objects") else . end
        | if any([(.methods // {}), (.search_spaces // {})][];
            any(to_entries[]; (.key as $id | $selected | index($id)) == null or (.value | type != "object")))
          then error("Config may override only selected methods, using objects") else . end
    ' "$overlay")" || die 'Invalid local config'
fi
uv_args=(uv run --project "$repo_root" --locked --extra benchmark)
if [ "$method" = all ] || [ "$method" = graphany_arxiv ]; then uv_args+=(--extra graphany); fi
config_json="$overlay_json"
if "$smoke"; then
    command -v uv >/dev/null || die 'uv is required'
    smoke_config="$(
        for id in "${methods[@]}"; do
            "${uv_args[@]}" nodeground methods --method "$id" || exit
        done | jq -cs '
            {predictor_max_epochs:3, predictor_patience:2, polynormer_local_epochs:1,
             nodepfn_n_ensemble:1, node4all_feature_budget:32768} as $limits
            | def caps($names; $space):
                reduce ($limits | to_entries[]) as $limit ({};
                    if ($names | index($limit.key)) != null then .[$limit.key] =
                        (if $space then {kind:"choice", values:[$limit.value]} else $limit.value end)
                    else . end);
            reduce .[] as $info ({methods:{}, search_spaces:{}};
                .methods[$info.method] = caps($info.defaults | keys; false)
                | .search_spaces[$info.method] = caps([$info.search_space[].name]; true))
        '
    )" || die 'Could not inspect model settings'
    config_json="$(printf '%s\n' "$overlay_json" "$smoke_config" | jq -cs '.[0] * .[1]')"
fi
temp_config=''
config_args=()
if [ -n "$overlay" ] || "$smoke"; then
    temp_config="$(mktemp "${TMPDIR:-/tmp}/nodeground-recipe.XXXXXX")"
    trap 'rm -f -- "$temp_config"' EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    printf '%s\n' "$config_json" > "$temp_config"
    config_args=(--config "$temp_config")
fi
run=("${uv_args[@]}" nodeground run --methods "${methods[@]}" --experiment "$experiment"
    --output "$output" --device "$device" --mode "$mode" --search-budget "$budget" "${config_args[@]}"
    --datasets "${datasets[@]}" --ratios "${ratios[@]}")
if "$retry"; then run+=(--retry-failures); fi
verify=("${uv_args[@]}" nodeground verify --manifest "$output/manifest.json")
report_cmd=("${uv_args[@]}" nodeground report --results "$output" --output "$output/report" --format png)
printf 'Scope: %s methods, %s datasets, %s ratios, mode=%s, candidate ceiling=%s\n' \
    "${#methods[@]}" "${#datasets[@]}" "${#ratios[@]}" "$mode" "$budget"
print_command() { printf '%q ' "$@"; printf '\n'; }
if "$dry_run"; then
    printf 'Config overrides (remaining settings use code defaults):\n%s\n' "$config_json"
    print_command "${run[@]}"; print_command "${verify[@]}"
    if "$report"; then print_command "${report_cmd[@]}"; fi
    exit 0
fi
command -v uv >/dev/null || die 'uv is required'
"${run[@]}"
jq -e '.status == "complete"' "$output/manifest.json" >/dev/null \
    || die 'Run did not produce complete requested coverage'
"${verify[@]}"
if "$smoke"; then
    cell_files=("$output"/cells/*/cell.json)
    [ -f "${cell_files[0]}" ] || die 'Smoke produced no completed cells'
    printf '%s\0' "${cell_files[@]}" \
        | xargs -0 jq -e -s 'all(.[]; (.results | length) > 0 and all(.results[]; .status == "ok"))' \
        >/dev/null || die 'Smoke contains failed results; inspect cell logs'
fi
if "$report"; then "${report_cmd[@]}"; fi
