# 在 Windows 上用系统自带中文语音合成提示音，再用 pscp 传到板子 /root/rubcheck/voice/
# 板上 melotts 只有全 NPU 版本，而系统跑在 vnpu 模式下，加载不了，所以在电脑上合成。
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SelectVoice("Microsoft Huihui Desktop")
$s.Rate = 1
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(
    48000,
    [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
    [System.Speech.AudioFormat.AudioChannel]::Mono)
$out = Join-Path $PSScriptRoot "..\assets\voice"
New-Item -ItemType Directory -Force $out | Out-Null
Get-Content (Join-Path $PSScriptRoot "..\assets\voice_lines.txt") -Encoding UTF8 | ForEach-Object {
    if ($_ -match '^(.+?)\|(.+)$') {
        $s.SetOutputToWaveFile((Join-Path $out "$($Matches[1]).wav"), $fmt)
        $s.Speak($Matches[2])
        $s.SetOutputToNull()
    }
}
$s.Dispose()
