param(
    [string]$NotebookPath = "banglacaption40k-xai-retrieval-benchmark.ipynb",
    [string]$OutputDir = "src"
)

$ErrorActionPreference = "Stop"

function Get-SourceText {
    param([Parameter(Mandatory = $true)]$Cell)

    if ($null -eq $Cell.source) {
        return ""
    }

    if ($Cell.source -is [array]) {
        return [string]::Join("", [string[]]$Cell.source)
    }

    return [string]$Cell.source
}

function ConvertTo-Slug {
    param([Parameter(Mandatory = $true)][string]$Text)

    $slug = $Text.ToLowerInvariant()
    $slug = $slug -replace "&", " and "
    $slug = $slug -replace "[^a-z0-9]+", "_"
    $slug = $slug.Trim("_")

    if ([string]::IsNullOrWhiteSpace($slug)) {
        return "section"
    }

    return $slug
}

function Convert-NotebookCode {
    param([Parameter(Mandatory = $true)][string]$Code)

    $converted = New-Object System.Collections.Generic.List[string]
    foreach ($line in ($Code -split "\r?\n", -1)) {
        if ($line -match "^\s*(%%|%|!)") {
            $converted.Add("# NOTE: Notebook-only command commented during export: $line")
        }
        else {
            $line = $line -replace '^(DATASET_ROOT\s*=\s*)"/kaggle/input/banglacaption20k"', '$1os.getenv("DATASET_ROOT", "/kaggle/input/banglacaption20k")'
            $line = $line -replace '^(DATASET_ROOT\s*=\s*)"/kaggle/input/datasets/inboxhasibur/banglacaption20k"', '$1os.getenv("DATASET_ROOT", "/kaggle/input/datasets/inboxhasibur/banglacaption20k")'
            $line = $line -replace '^(OUTPUT_ROOT\s*=\s*)"/kaggle/working/outputs"', '$1os.getenv("OUTPUT_ROOT", "/kaggle/working/outputs")'
            $converted.Add($line)
        }
    }

    return ($converted -join [Environment]::NewLine)
}

$resolvedNotebook = Resolve-Path -LiteralPath $NotebookPath
$json = [System.IO.File]::ReadAllText($resolvedNotebook, [System.Text.Encoding]::UTF8)
$notebook = $json | ConvertFrom-Json

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

$sections = New-Object System.Collections.Generic.List[object]
$current = $null
$cellNumber = 0

function New-Section {
    param(
        [Parameter(Mandatory = $true)][int]$Number,
        [Parameter(Mandatory = $true)][string]$Title
    )

    return [pscustomobject]@{
        Number = $Number
        Title = $Title
        Cells = New-Object System.Collections.Generic.List[object]
    }
}

foreach ($cell in $notebook.cells) {
    $cellNumber += 1
    $source = Get-SourceText -Cell $cell
    $firstLine = (($source.Trim() -split "\r?\n") | Select-Object -First 1)

    if ($cell.cell_type -eq "markdown" -and $firstLine -match "^#\s*Section\s+(\d+)\s+\S+\s+(.+)$") {
        $sectionNumber = [int]$Matches[1]
        $sectionTitle = $Matches[2].Trim()
        $current = New-Section -Number $sectionNumber -Title $sectionTitle
        $sections.Add($current)
        continue
    }

    if ($cell.cell_type -eq "code" -and -not [string]::IsNullOrWhiteSpace($source)) {
        if ($firstLine -match "Cell\s+10\.\d+:" -and (($null -eq $current) -or $current.Number -ne 10)) {
            $current = New-Section -Number 10 -Title "Fine-Tuned Retrieval Evaluation"
            $sections.Add($current)
        }

        if ($null -eq $current) {
            $current = New-Section -Number 0 -Title "Notebook Preamble"
            $sections.Add($current)
        }

        $current.Cells.Add([pscustomobject]@{
            CellNumber = $cellNumber
            Source = $source
        })
    }
}

$utf8NoBom = New-Object System.Text.UTF8Encoding $false
$generated = New-Object System.Collections.Generic.List[string]

foreach ($section in $sections) {
    if ($section.Cells.Count -eq 0) {
        continue
    }

    $fileName = "{0:D2}_{1}.py" -f $section.Number, (ConvertTo-Slug -Text $section.Title)
    $outputPath = Join-Path $OutputDir $fileName
    $lines = New-Object System.Collections.Generic.List[string]

    $lines.Add('"""')
    $lines.Add("Notebook section $($section.Number): $($section.Title)")
    $lines.Add("")
    $lines.Add("Generated from $NotebookPath. Run from the repository root.")
    $lines.Add("Notebook-only shell and magic commands are preserved as comments.")
    $lines.Add('"""')
    $lines.Add("")

    foreach ($codeCell in $section.Cells) {
        $lines.Add("# %% Notebook cell $($codeCell.CellNumber)")
        $lines.Add((Convert-NotebookCode -Code $codeCell.Source).TrimEnd())
        $lines.Add("")
    }

    [System.IO.File]::WriteAllText((Join-Path (Get-Location) $outputPath), (($lines -join [Environment]::NewLine) + [Environment]::NewLine), $utf8NoBom)
    $generated.Add($outputPath)
}

$initPath = Join-Path $OutputDir "__init__.py"
if (-not (Test-Path -LiteralPath $initPath)) {
    [System.IO.File]::WriteAllText((Join-Path (Get-Location) $initPath), "", $utf8NoBom)
}

Write-Output "Generated $($generated.Count) Python files:"
$generated | ForEach-Object { Write-Output " - $_" }
