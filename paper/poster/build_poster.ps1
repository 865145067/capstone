$ErrorActionPreference = "Stop"

function New-ColorValue {
    param(
        [int]$R,
        [int]$G,
        [int]$B
    )
    return $R + ($G * 256) + ($B * 65536)
}

function Set-TextBoxStyle {
    param(
        $Shape,
        [string]$Text,
        [string]$FontName = "Arial",
        [int]$FontSize = 20,
        [int]$FontColor = 0,
        [bool]$Bold = $false,
        [int]$ParagraphAlign = 1,
        [single]$MarginLeft = 12,
        [single]$MarginRight = 12,
        [single]$MarginTop = 10,
        [single]$MarginBottom = 10
    )

    $Shape.TextFrame.TextRange.Text = $Text
    $Shape.TextFrame.TextRange.Font.Name = $FontName
    $Shape.TextFrame.TextRange.Font.Size = $FontSize
    $Shape.TextFrame.TextRange.Font.Bold = $(if ($Bold) { -1 } else { 0 })
    $Shape.TextFrame.TextRange.Font.Color.RGB = $FontColor
    $Shape.TextFrame.TextRange.ParagraphFormat.Alignment = $ParagraphAlign
    $Shape.TextFrame.MarginLeft = $MarginLeft
    $Shape.TextFrame.MarginRight = $MarginRight
    $Shape.TextFrame.MarginTop = $MarginTop
    $Shape.TextFrame.MarginBottom = $MarginBottom
    $Shape.TextFrame.WordWrap = -1
    $Shape.TextFrame.AutoSize = 0
}

function Set-BoxStyle {
    param(
        $Shape,
        [int]$FillColor,
        [int]$LineColor,
        [single]$LineWeight = 1.25
    )

    $Shape.Fill.Visible = -1
    $Shape.Fill.Solid()
    $Shape.Fill.ForeColor.RGB = $FillColor
    $Shape.Line.Visible = -1
    $Shape.Line.ForeColor.RGB = $LineColor
    $Shape.Line.Weight = $LineWeight
}

function Add-FittedPicture {
    param(
        $Slide,
        [string]$ImagePath,
        [single]$Left,
        [single]$Top,
        [single]$MaxWidth,
        [single]$MaxHeight,
        [int]$BorderColor
    )

    $pic = $Slide.Shapes.AddPicture($ImagePath, 0, -1, $Left, $Top, -1, -1)
    $ratio = [Math]::Min($MaxWidth / $pic.Width, $MaxHeight / $pic.Height)
    $pic.LockAspectRatio = -1
    $pic.Width = [single]($pic.Width * $ratio)
    $pic.Height = [single]($pic.Height * $ratio)
    $pic.Left = [single]($Left + (($MaxWidth - $pic.Width) / 2))
    $pic.Top = [single]($Top + (($MaxHeight - $pic.Height) / 2))
    $pic.Line.Visible = -1
    $pic.Line.ForeColor.RGB = $BorderColor
    $pic.Line.Weight = 1
    return $pic
}

$templatePath = "D:\xwechat_files\wxid_qx3fr4b7tz1c21_36be\msg\file\2026-04\8. Suggested-Template-for-POSTER.ppt"
$outputDir = "D:\capstone\capstone\paper\poster"
$outputPptx = Join-Path $outputDir "Capstone_Poster_Draft.pptx"
$outputPdf = Join-Path $outputDir "Capstone_Poster_Draft.pdf"
$previewPath = Join-Path $outputDir "Capstone_Poster_Draft.png"
$figureDir = "D:\capstone\capstone\paper\school_thesis\figures"

if (!(Test-Path $outputDir)) {
    New-Item -ItemType Directory -Path $outputDir | Out-Null
}

$bgColor = New-ColorValue 244 247 251
$titleColor = New-ColorValue 16 63 120
$bodyColor = New-ColorValue 31 31 31
$boxFill = New-ColorValue 255 255 255
$boxLine = New-ColorValue 201 214 229
$accentFill = New-ColorValue 16 63 120

$ppt = $null
$presentation = $null
$slide = $null

try {
    $ppt = New-Object -ComObject PowerPoint.Application
    $ppt.Visible = -1
    $presentation = $ppt.Presentations.Open($templatePath, $false, $false, $false)
    $slide = $presentation.Slides.Item(1)

    $slide.FollowMasterBackground = 0
    $slide.Background.Fill.Visible = -1
    $slide.Background.Fill.Solid()
    $slide.Background.Fill.ForeColor.RGB = $bgColor

    $titleShape = $slide.Shapes.Item(1)
    $authorShape = $slide.Shapes.Item(2)
    $affShape = $slide.Shapes.Item(3)
    $introBox = $slide.Shapes.Item(4)
    $resultsBox = $slide.Shapes.Item(5)
    $conclusionBox = $slide.Shapes.Item(6)
    $methodsBox = $slide.Shapes.Item(7)
    $refsBox = $slide.Shapes.Item(8)
    $introHeading = $slide.Shapes.Item(9)
    $methodsHeading = $slide.Shapes.Item(10)
    $resultsHeading = $slide.Shapes.Item(11)
    $conclusionHeading = $slide.Shapes.Item(12)
    $refsHeading = $slide.Shapes.Item(13)

    $introBox.Height = 710
    $conclusionBox.Height = 980
    $refsBox.Top = 1415
    $refsBox.Height = 250

    foreach ($box in @($introBox, $resultsBox, $conclusionBox, $methodsBox, $refsBox)) {
        Set-BoxStyle -Shape $box -FillColor $boxFill -LineColor $boxLine
    }

    $resultsHeading.TextFrame.TextRange.Text = "Analysis and Results"

    foreach ($heading in @($introHeading, $methodsHeading, $resultsHeading, $conclusionHeading, $refsHeading)) {
        Set-TextBoxStyle -Shape $heading -Text $heading.TextFrame.TextRange.Text -FontName "Arial" -FontSize 30 -FontColor $titleColor -Bold $true -ParagraphAlign 2 -MarginLeft 0 -MarginRight 0 -MarginTop 0 -MarginBottom 0
    }

    Set-TextBoxStyle -Shape $titleShape -Text "A Multimodal Speech-Gesture Communication System`nwith Landmark-Based Gesture Understanding" -FontName "Arial" -FontSize 46 -FontColor $titleColor -Bold $true -ParagraphAlign 2 -MarginLeft 0 -MarginRight 0 -MarginTop 0 -MarginBottom 0
    Set-TextBoxStyle -Shape $authorShape -Text "Zhuoqing Zhong and Dr. Nasser Mustafa" -FontName "Arial" -FontSize 24 -FontColor $bodyColor -Bold $false -ParagraphAlign 2 -MarginLeft 0 -MarginRight 0 -MarginTop 0 -MarginBottom 0
    Set-TextBoxStyle -Shape $affShape -Text "Department of Computer Science and Technology, Wenzhou-Kean University | Student ID: 1235539 | zhongzh@kean.edu" -FontName "Arial" -FontSize 17 -FontColor $bodyColor -Bold $false -ParagraphAlign 2 -MarginLeft 0 -MarginRight 0 -MarginTop 0 -MarginBottom 0

    $introText = @"
Background:
Daily communication often moves between gesture, speech, and text rather than staying in a single modality.

Implemented prototype:
- Gesture to Text
- Speech to Text
- Text to Speech
- Text to Gesture

Research emphasis:
The main trained contribution is the gesture-understanding branch, which was optimized on a curated WLASL30 benchmark and then integrated into the deployed system.

Deployment note:
Recognized gesture labels can also be converted into spoken output through the text-to-speech branch.
"@
    Set-TextBoxStyle -Shape $introBox -Text $introText -FontName "Arial" -FontSize 20 -FontColor $bodyColor -Bold $false -ParagraphAlign 1 -MarginLeft 18 -MarginRight 18 -MarginTop 16 -MarginBottom 16

    $methodsText = @"
Materials:
Verified WLASL30 subset with 301 train, 73 validation, and 51 test clips after local corpus checking.

Processing pipeline:
1. Uniformly sample frames from each gesture clip.
2. Extract HolisticFocusV2 landmark descriptors.
3. Train a class-balanced Random Forest classifier.
4. Apply a confidence-aware rerank rule to low-margin predictions.

Design rationale:
The final representation emphasizes hand shape, body-relative position, two-hand interaction, and short-range motion rather than generic RGB appearance.
"@
    Set-TextBoxStyle -Shape $methodsBox -Text $methodsText -FontName "Arial" -FontSize 18 -FontColor $bodyColor -Bold $false -ParagraphAlign 1 -MarginLeft 18 -MarginRight 18 -MarginTop 14 -MarginBottom 14

    $resultsText = @"
The final WLASL30 gesture branch did not come from a single one-step design. It emerged from a preserved sequence of experiments that moved from RGB and deep-feature baselines to holistic landmarks, HolisticFocus, HolisticFocusV2, and the final confidence-aware rerank policy.

On the official WLASL30 split, the deployed system reached 70.59% top-1 on the test set. An OpenHands-inspired temporal landmark branch was also implemented and validated, but its GRU-based sequence classifier reached 51.02% test top-1 and therefore remained a comparison branch rather than the final deployed backend.
"@
    Set-TextBoxStyle -Shape $resultsBox -Text $resultsText -FontName "Arial" -FontSize 18 -FontColor $bodyColor -Bold $false -ParagraphAlign 1 -MarginLeft 18 -MarginRight 18 -MarginTop 16 -MarginBottom 16

    $conclusionText = @"
Key findings:
- The final prototype works as a multimodal communication system, not just an offline recognizer.
- Landmark design contributed more than simply increasing model complexity.
- HolisticFocusV2 plus a conservative rerank produced the strongest deployed branch.
- The OpenHands-inspired temporal branch is promising, but it did not surpass the final system.

Future work:
Stronger temporal modeling, larger vocabularies, and richer text-to-gesture generation.

Prototype significance:
The trained gesture model is visible in the final interface instead of remaining only an offline experiment.
"@
    Set-TextBoxStyle -Shape $conclusionBox -Text $conclusionText -FontName "Arial" -FontSize 20 -FontColor $bodyColor -Bold $false -ParagraphAlign 1 -MarginLeft 18 -MarginRight 18 -MarginTop 16 -MarginBottom 16

    $refsText = @"
[1] Li et al., WLASL, CVPR 2020.
[2] Radford et al., Whisper, 2022.
[3] Lugaresi et al., MediaPipe, 2019.
[4] Breiman, Random Forests, 2001.
[5] Selvaraj et al., OpenHands, 2021.
"@
    Set-TextBoxStyle -Shape $refsBox -Text $refsText -FontName "Arial" -FontSize 15 -FontColor $bodyColor -Bold $false -ParagraphAlign 1 -MarginLeft 16 -MarginRight 16 -MarginTop 12 -MarginBottom 12

    $callout = $slide.Shapes.AddShape(5, 972, 610, 694, 64)
    $callout.Fill.Visible = -1
    $callout.Fill.Solid()
    $callout.Fill.ForeColor.RGB = $accentFill
    $callout.Line.Visible = 0
    Set-TextBoxStyle -Shape $callout -Text "Final WLASL30 Gesture Model: 70.59% Test Top-1" -FontName "Arial" -FontSize 24 -FontColor $boxFill -Bold $true -ParagraphAlign 2 -MarginLeft 8 -MarginRight 8 -MarginTop 8 -MarginBottom 8

    $callout2 = $slide.Shapes.AddShape(5, 1055, 1205, 520, 52)
    $callout2.Fill.Visible = -1
    $callout2.Fill.Solid()
    $callout2.Fill.ForeColor.RGB = (New-ColorValue 230 239 250)
    $callout2.Line.Visible = -1
    $callout2.Line.ForeColor.RGB = $boxLine
    Set-TextBoxStyle -Shape $callout2 -Text "Rerank improves 34/51 to 36/51 on the held-out test split." -FontName "Arial" -FontSize 18 -FontColor $titleColor -Bold $true -ParagraphAlign 2 -MarginLeft 8 -MarginRight 8 -MarginTop 8 -MarginBottom 8

    $systemFig = Join-Path $figureDir "system_overview_custom.png"
    $methodFig = Join-Path $figureDir "gesture_pipeline_custom_cropped.png"
    $resultsFig = Join-Path $figureDir "wlasl30_progression.png"
    $confFig = Join-Path $figureDir "wlasl30_final_confusion.png"
    $qualFig = Join-Path $figureDir "wlasl30_qualitative_outputs.png"

    Add-FittedPicture -Slide $slide -ImagePath $systemFig -Left 95 -Top 770 -MaxWidth 740 -MaxHeight 210 -BorderColor $boxLine | Out-Null
    Add-FittedPicture -Slide $slide -ImagePath $methodFig -Left 95 -Top 1275 -MaxWidth 735 -MaxHeight 315 -BorderColor $boxLine | Out-Null
    Add-FittedPicture -Slide $slide -ImagePath $resultsFig -Left 972 -Top 785 -MaxWidth 694 -MaxHeight 275 -BorderColor $boxLine | Out-Null
    Add-FittedPicture -Slide $slide -ImagePath $confFig -Left 972 -Top 1225 -MaxWidth 360 -MaxHeight 285 -BorderColor $boxLine | Out-Null
    Add-FittedPicture -Slide $slide -ImagePath $qualFig -Left 1805 -Top 945 -MaxWidth 690 -MaxHeight 560 -BorderColor $boxLine | Out-Null

    $tblShape = $slide.Shapes.AddTable(7, 3, 1365, 1218, 292, 266)
    $tbl = $tblShape.Table
    $tableData = @(
        @("Stage","Val","Test"),
        @("Deep","30.14","23.53"),
        @("Holistic","54.79","54.90"),
        @("Tuned","58.90","60.78"),
        @("FocusV2","58.90","66.67"),
        @("Rerank","61.64","70.59"),
        @("Temp GRU","54.69","51.02")
    )
    for ($r = 1; $r -le 7; $r++) {
        for ($c = 1; $c -le 3; $c++) {
            $cell = $tbl.Cell($r, $c).Shape
            $cell.Fill.Visible = -1
            $cell.Fill.Solid()
            $cell.TextFrame.TextRange.Text = $tableData[$r-1][$c-1]
            $cell.TextFrame.TextRange.Font.Name = "Arial"
            $cell.TextFrame.TextRange.Font.Size = 14
            $cell.TextFrame.TextRange.ParagraphFormat.Alignment = 2
            $cell.TextFrame.MarginLeft = 4
            $cell.TextFrame.MarginRight = 4
            $cell.TextFrame.MarginTop = 2
            $cell.TextFrame.MarginBottom = 2
            if ($r -eq 1) {
                $cell.Fill.ForeColor.RGB = $titleColor
                $cell.TextFrame.TextRange.Font.Color.RGB = $boxFill
                $cell.TextFrame.TextRange.Font.Bold = -1
            }
            else {
                $cell.Fill.ForeColor.RGB = $boxFill
                $cell.TextFrame.TextRange.Font.Color.RGB = $bodyColor
                $cell.TextFrame.TextRange.Font.Bold = 0
            }
        }
    }

    $slide.Shapes.AddTextbox(1, 210, 985, 510, 48) | Out-Null
    Set-TextBoxStyle -Shape $slide.Shapes.Item($slide.Shapes.Count) -Text "System view: one interface connects the four communication pathways while keeping gesture understanding as the main trained branch." -FontName "Arial" -FontSize 15 -FontColor $bodyColor -Bold $false -ParagraphAlign 2 -MarginLeft 0 -MarginRight 0 -MarginTop 0 -MarginBottom 0

    $slide.Shapes.AddTextbox(1, 175, 1595, 575, 48) | Out-Null
    Set-TextBoxStyle -Shape $slide.Shapes.Item($slide.Shapes.Count) -Text "Pipeline view: the deployed gesture branch combines sign-aware landmarks, a Random Forest classifier, and a conservative rerank stage." -FontName "Arial" -FontSize 15 -FontColor $bodyColor -Bold $false -ParagraphAlign 2 -MarginLeft 0 -MarginRight 0 -MarginTop 0 -MarginBottom 0

    $slide.Shapes.AddTextbox(1, 1015, 1070, 610, 54) | Out-Null
    Set-TextBoxStyle -Shape $slide.Shapes.Item($slide.Shapes.Count) -Text "Progression evidence: representation redesign, not generic model complexity, drove the largest improvement on WLASL30." -FontName "Arial" -FontSize 15 -FontColor $bodyColor -Bold $false -ParagraphAlign 2 -MarginLeft 0 -MarginRight 0 -MarginTop 0 -MarginBottom 0

    $slide.Shapes.AddTextbox(1, 975, 1518, 360, 58) | Out-Null
    Set-TextBoxStyle -Shape $slide.Shapes.Item($slide.Shapes.Count) -Text "Confusion evidence: most remaining errors cluster in a limited set of classes rather than spreading uniformly across the vocabulary." -FontName "Arial" -FontSize 14 -FontColor $bodyColor -Bold $false -ParagraphAlign 2 -MarginLeft 0 -MarginRight 0 -MarginTop 0 -MarginBottom 0

    $slide.Shapes.AddTextbox(1, 1360, 1490, 300, 86) | Out-Null
    Set-TextBoxStyle -Shape $slide.Shapes.Item($slide.Shapes.Count) -Text "Evaluation summary: the final rerank stage improves the held-out WLASL30 result to 70.59% and outperforms the temporal GRU comparison branch." -FontName "Arial" -FontSize 14 -FontColor $bodyColor -Bold $false -ParagraphAlign 2 -MarginLeft 0 -MarginRight 0 -MarginTop 0 -MarginBottom 0

    $slide.Shapes.AddTextbox(1, 1820, 1512, 650, 80) | Out-Null
    Set-TextBoxStyle -Shape $slide.Shapes.Item($slide.Shapes.Count) -Text "Prototype outputs: representative deployed examples show both stable predictions and rerank-corrected cases, confirming that the trained gesture branch is integrated into the final interface rather than remaining only an offline benchmark result." -FontName "Arial" -FontSize 14 -FontColor $bodyColor -Bold $false -ParagraphAlign 2 -MarginLeft 0 -MarginRight 0 -MarginTop 0 -MarginBottom 0

    $presentation.SaveAs($outputPptx, 24)
    $presentation.SaveAs($outputPdf, 32)
    $slide.Export($previewPath, "PNG", 2592, 1728)
}
finally {
    if ($presentation -ne $null) {
        $presentation.Close()
    }
    if ($ppt -ne $null) {
        $ppt.Quit()
    }
    [System.Runtime.Interopservices.Marshal]::ReleaseComObject($slide) | Out-Null 2>$null
    [System.Runtime.Interopservices.Marshal]::ReleaseComObject($presentation) | Out-Null 2>$null
    [System.Runtime.Interopservices.Marshal]::ReleaseComObject($ppt) | Out-Null 2>$null
    [gc]::Collect()
    [gc]::WaitForPendingFinalizers()
}

Write-Output "Poster created:"
Write-Output $outputPptx
Write-Output $outputPdf
Write-Output $previewPath
