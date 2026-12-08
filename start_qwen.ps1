param(
    [string]$Server = (Join-Path $PSScriptRoot '.course-tools/llama/runtime/llama-server.exe'),
    [string]$Model = (Join-Path $PSScriptRoot 'models/Qwen4-35B-A3B-IQ1_S.gguf'),
    [string]$Device = 'Vulkan0',
    [int]$Port = 8080,
    [int]$CpuMoeLayers = 10,
    [int]$Parallel = 3
)

$ErrorActionPreference = 'Stop'
$Server = (Resolve-Path -LiteralPath $Server).Path
$Model = (Resolve-Path -LiteralPath $Model).Path
& $Server --model $Model --alias Qwen4-35B-A3B-IQ1_S --host 127.0.0.1 --port $Port `
    --device $Device --n-gpu-layers 99 --n-cpu-moe $CpuMoeLayers `
    --override-tensor 'per_layer_token_embd=CPU' --parallel $Parallel `
    --ctx-size (4096 * $Parallel) --no-warmup --cache-ram 0 --reasoning off
exit $LASTEXITCODE
