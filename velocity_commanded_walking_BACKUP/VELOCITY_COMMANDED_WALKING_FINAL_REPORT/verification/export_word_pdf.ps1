$ErrorActionPreference = 'Stop'
$docPath = (Resolve-Path '..\FINAL_VELOCITY_COMMANDED_WALKING_REPORT.docx').Path
$pdfPath = Join-Path (Resolve-Path '..').Path 'FINAL_VELOCITY_COMMANDED_WALKING_REPORT.pdf'
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($docPath, $false, $true)
    $doc.ExportAsFixedFormat($pdfPath, 17)
    $doc.Close(0)
} finally {
    $word.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
}
if (!(Test-Path $pdfPath) -or (Get-Item $pdfPath).Length -lt 100000) { throw 'Word PDF export did not produce the expected non-empty report.' }
Write-Output "Exported Word-rendered PDF: $pdfPath"
