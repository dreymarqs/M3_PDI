param([string]$Pasta, [string]$Previa)
# Relatorio: atualiza sumario/campos no Word e salva PDF. Slides: PDF + PNG de cada slide para conferencia.
$docx = Join-Path $Pasta "Relatorio_M3_Nilson_Andrey.docx"
$pptx = Join-Path $Pasta "Apresentacao_M3_Nilson_Andrey.pptx"
New-Item -ItemType Directory -Force $Previa | Out-Null

$word = New-Object -ComObject Word.Application
$word.Visible = $false
$d = $word.Documents.Open($docx)
$d.Fields.Update() | Out-Null
foreach ($t in $d.TablesOfContents) { $t.Update() }
$d.Save()
$d.SaveAs([ref](Join-Path $Pasta "Relatorio_M3_Nilson_Andrey.pdf"), [ref]17)
$paginas = $d.ComputeStatistics(2)
$d.Close()
$word.Quit()
"relatorio: $paginas paginas"

$pp = New-Object -ComObject PowerPoint.Application
$p = $pp.Presentations.Open($pptx, $true, $false, $false)
$p.SaveAs((Join-Path $Pasta "Apresentacao_M3_Nilson_Andrey.pdf"), 32)
$i = 1
foreach ($s in $p.Slides) { $s.Export((Join-Path $Previa ("slide{0:D2}.png" -f $i)), "PNG", 1280, 720); $i++ }
$p.Close()
$pp.Quit()
"slides: $($i - 1)"
