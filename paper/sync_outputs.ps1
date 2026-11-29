param()
$ErrorActionPreference = "Stop"

$repoRoot = "c:\Code\statistical_learning"
$draftPath = Join-Path $repoRoot "paper\draft.md"
$readmePath = Join-Path $repoRoot "README.md"
$htmlPath = Join-Path $repoRoot "paper\draft.html"

$utf8NoBom = [System.Text.UTF8Encoding]::new($false)
$draft = [System.IO.File]::ReadAllText($draftPath, $utf8NoBom)
$readmeOld = [System.IO.File]::ReadAllText($readmePath, $utf8NoBom)

# --- 1. Sync README.md ---
$codeIdx = $readmeOld.IndexOf("`n# Code")
if ($codeIdx -lt 0) { throw "Could not find # Code section in README.md" }
$codeSection = $readmeOld.Substring($codeIdx)

$body = $draft -replace '\(figures/', '(paper/figures/'
$body = $body -replace '\(\.\./plots/', '(plots/'

$nl = if ($body.Contains("`r`n")) { "`r`n" } else { "`n" }
$firstNl = $body.IndexOf($nl)
$linkBar = "${nl}${nl}> Working manuscript draft ([Markdown](paper/draft.md) · [HTML](paper/draft.html)) · ELSC Annual Retreat 2026 Poster: [PDF](poster/poster.pdf) · [HTML](poster/index.html)"
$body = $body.Substring(0, $firstNl) + $linkBar + $body.Substring($firstNl)

$bt3 = [string]::new([char]96, 3)
$bt1 = [string]::new([char]96, 1)
$body = [regex]::Replace($body, '(?ms)^\$\$\r?\n(.*?)\r?\n\$\$', {
    param($m)
    $bt3 + "math" + $nl + $m.Groups[1].Value + $nl + $bt3
})
$body = [regex]::Replace($body, '(?<!\$)\$(?!\$)([^\$\r\n]+?)(?<!\$)\$(?!\$)', {
    param($m)
    '$' + $bt1 + $m.Groups[1].Value + $bt1 + '$'
})

$finalReadme = $body.TrimEnd() + $nl + $nl + "---" + $nl + $codeSection.TrimStart("`r", "`n")
[System.IO.File]::WriteAllText($readmePath, $finalReadme, $utf8NoBom)

# --- 2. Build paper/draft.html ---
function Format-Inline([string]$text) {
    # Protect inline math $...$ from markdown emphasis parsing
    $mathStore = [System.Collections.Generic.List[string]]::new()
    $t = [regex]::Replace($text, '(?<!\$)\$(?!\$)([^\$\r\n]+?)(?<!\$)\$(?!\$)', {
        param($m)
        $idx = $mathStore.Count
        $mathStore.Add($m.Value)
        "@@MATH_${idx}@@"
    })
    # Protect inline code `...`
    $codeStore = [System.Collections.Generic.List[string]]::new()
    $t = [regex]::Replace($t, '`([^`]+)`', {
        param($m)
        $idx = $codeStore.Count
        $esc = [System.Net.WebUtility]::HtmlEncode($m.Groups[1].Value)
        $codeStore.Add("<code>$esc</code>")
        "@@CODE_${idx}@@"
    })
    $t = [System.Net.WebUtility]::HtmlEncode($t)
    # Links [text](url)
    $t = [regex]::Replace($t, '\[([^\]]+)\]\(([^)]+)\)', '<a href="$2">$1</a>')
    # Bold **...**
    $t = [regex]::Replace($t, '\*\*([^*]+)\*\*', '<strong>$1</strong>')
    # Italic *...*
    $t = [regex]::Replace($t, '(?<!\*)\*([^*]+)\*(?!\*)', '<em>$1</em>')
    # Restore code and math
    for ($i = 0; $i -lt $codeStore.Count; $i++) {
        $t = $t.Replace("@@CODE_${i}@@", $codeStore[$i])
    }
    for ($i = 0; $i -lt $mathStore.Count; $i++) {
        $escMath = [System.Net.WebUtility]::HtmlEncode($mathStore[$i])
        $t = $t.Replace("@@MATH_${i}@@", $escMath)
    }
    return $t
}

$lines = $draft -split '\r?\n'
$sb = [System.Text.StringBuilder]::new()
$inUl = $false
$inOl = $false
$inMath = $false
$inRefs = $false
$mathBuf = [System.Text.StringBuilder]::new()

function Close-Lists {
    if ($script:inUl) { [void]$sb.AppendLine("</ul>"); $script:inUl = $false }
    if ($script:inOl) { [void]$sb.AppendLine("</ol>"); $script:inOl = $false }
}

$titleText = "Manuscript Draft"
for ($i = 0; $i -lt $lines.Count; $i++) {
    $line = $lines[$i]

    if ($inMath) {
        if ($line.Trim() -eq '$$') {
            $escM = [System.Net.WebUtility]::HtmlEncode($mathBuf.ToString().Trim())
            $dd = '$$'
            [void]$sb.AppendLine('<div class="math-block">' + $dd + "`n" + $escM + "`n" + $dd + '</div>')
            $mathBuf.Clear() | Out-Null
            $inMath = $false
        } else {
            [void]$mathBuf.AppendLine($line)
        }
        continue
    }

    if ($line.Trim() -eq '$$') {
        Close-Lists
        $inMath = $true
        $mathBuf.Clear() | Out-Null
        continue
    }

    if ($line.Trim() -eq '') {
        Close-Lists
        continue
    }

    if ($line.Trim() -eq '---') {
        Close-Lists
        if ($inRefs) { [void]$sb.AppendLine("</div>"); $inRefs = $false }
        [void]$sb.AppendLine("<hr />")
        continue
    }

    # Headings
    if ($line -match '^(#{1,4})\s+(.+)$') {
        Close-Lists
        $lvl = $matches[1].Length
        $hText = $matches[2].Trim()
        if ($lvl -eq 1) { $titleText = $hText }
        if ($inRefs -and $lvl -le 2) { [void]$sb.AppendLine("</div>"); $inRefs = $false }
        $hHtml = Format-Inline $hText
        [void]$sb.AppendLine("<h$lvl>$hHtml</h$lvl>")
        if ($lvl -eq 2 -and $hText -eq 'References') {
            [void]$sb.AppendLine('<div class="references">')
            $inRefs = $true
        }
        continue
    }

    # Image + optional figure caption right after
    if ($line -match '^!\[([^\]]*)\]\(([^)]+)\)$') {
        Close-Lists
        $alt = [System.Net.WebUtility]::HtmlEncode($matches[1])
        $src = $matches[2]
        $capHtml = ""
        # Look ahead for caption line (skipping one blank line)
        $nextIdx = $i + 1
        while ($nextIdx -lt $lines.Count -and $lines[$nextIdx].Trim() -eq '') { $nextIdx++ }
        if ($nextIdx -lt $lines.Count -and $lines[$nextIdx] -match '^\*\*(Supplementary )?Figure [S0-9]+\.\*\*') {
            $capHtml = Format-Inline $lines[$nextIdx]
            $i = $nextIdx
        }
        [void]$sb.AppendLine("<figure>")
        [void]$sb.AppendLine("  <img src=""$src"" alt=""$alt"" loading=""lazy"" />")
        if ($capHtml -ne "") {
            [void]$sb.AppendLine("  <figcaption>$capHtml</figcaption>")
        }
        [void]$sb.AppendLine("</figure>")
        continue
    }

    # Unordered list
    if ($line -match '^-\s+(.+)$') {
        if ($inOl) { [void]$sb.AppendLine("</ol>"); $inOl = $false }
        if (-not $inUl) { [void]$sb.AppendLine("<ul>"); $inUl = $true }
        [void]$sb.AppendLine("  <li>$(Format-Inline $matches[1])</li>")
        continue
    }

    # Ordered list
    if ($line -match '^\d+\.\s+(.+)$') {
        if ($inUl) { [void]$sb.AppendLine("</ul>"); $inUl = $false }
        if (-not $inOl) { [void]$sb.AppendLine("<ol>"); $inOl = $true }
        [void]$sb.AppendLine("  <li>$(Format-Inline $matches[1])</li>")
        continue
    }

    # Author block (line with trailing two spaces)
    Close-Lists
    if ($line.EndsWith("  ") -and ($i + 1) -lt $lines.Count -and $lines[$i + 1].Trim() -ne '') {
        $p1 = Format-Inline $line.TrimEnd()
        $p2 = Format-Inline $lines[$i + 1].Trim()
        $i++
        [void]$sb.AppendLine("<p class=""authors"">$p1<br />$p2</p>")
        continue
    }

    [void]$sb.AppendLine("<p>$(Format-Inline $line)</p>")
}
Close-Lists
if ($inRefs) { [void]$sb.AppendLine("</div>") }

$htmlTemplate = @"
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>$([System.Net.WebUtility]::HtmlEncode($titleText))</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" />
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
    onload="renderMathInElement(document.body, {
      delimiters: [
        {left: '`$`$', right: '`$`$', display: true},
        {left: '`$', right: '`$', display: false}
      ],
      throwOnError: false
    });"></script>
  <style>
    :root {
      --bg: #fafafa;
      --paper: #ffffff;
      --text: #1f2328;
      --muted: #57606a;
      --border: #e1e4e8;
      --accent: #0969da;
      --code-bg: #f3f4f6;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 2rem 1rem 4rem;
      background: var(--bg);
      color: var(--text);
      font-family: "Georgia", "Charter", "Cambria", serif;
      font-size: 17px;
      line-height: 1.68;
    }
    main {
      max-width: 880px;
      margin: 0 auto;
      background: var(--paper);
      padding: 3rem 3.5rem;
      border: 1px solid var(--border);
      border-radius: 8px;
      box-shadow: 0 2px 12px rgba(0,0,0,0.04);
    }
    h1, h2, h3, h4 {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      color: #111827;
      line-height: 1.25;
      margin-top: 2rem;
      margin-bottom: 0.75rem;
    }
    h1 {
      font-size: 1.95rem;
      margin-top: 0;
      margin-bottom: 0.6rem;
      letter-spacing: -0.015em;
    }
    h2 {
      font-size: 1.38rem;
      border-bottom: 1px solid var(--border);
      padding-bottom: 0.35rem;
      margin-top: 2.4rem;
    }
    h3 { font-size: 1.12rem; margin-top: 1.8rem; }
    h4 { font-size: 1.0rem; color: #374151; margin-top: 1.4rem; }
    p.authors {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      font-size: 0.96rem;
      color: var(--muted);
      margin-top: 0.2rem;
      margin-bottom: 1.4rem;
    }
    p { margin: 0.85rem 0; text-align: justify; hyphens: auto; }
    ul, ol { margin: 0.75rem 0 1rem; padding-left: 1.6rem; }
    li { margin: 0.38rem 0; }
    code {
      font-family: "Consolas", "SFMono-Regular", Menlo, monospace;
      font-size: 0.86em;
      background: var(--code-bg);
      padding: 0.12em 0.35em;
      border-radius: 4px;
    }
    hr {
      border: 0;
      border-top: 1px solid var(--border);
      margin: 2rem 0;
    }
    figure {
      margin: 2rem 0;
      padding: 1rem;
      background: #ffffff;
      border: 1px solid var(--border);
      border-radius: 6px;
      text-align: center;
    }
    figure img {
      max-width: 100%;
      height: auto;
      display: block;
      margin: 0 auto;
    }
    figcaption {
      margin-top: 0.9rem;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      font-size: 0.89rem;
      line-height: 1.5;
      color: #374151;
      text-align: left;
    }
    .math-block {
      margin: 1.1rem 0;
      overflow-x: auto;
      text-align: center;
    }
    .references p {
      font-size: 0.93rem;
      line-height: 1.55;
      padding-left: 2rem;
      text-indent: -2rem;
      text-align: left;
      margin: 0.55rem 0;
    }
    a { color: var(--accent); text-decoration: none; }
    a:hover { text-decoration: underline; }
    @media (max-width: 720px) {
      main { padding: 1.5rem 1.25rem; }
      body { font-size: 16px; }
    }
    @media print {
      body { background: #fff; padding: 0; font-size: 11pt; }
      main { border: none; box-shadow: none; padding: 0; max-width: none; }
      figure { break-inside: avoid; border: none; padding: 0.4rem 0; }
    }
  </style>
</head>
<body>
  <main>
$($sb.ToString())
  </main>
</body>
</html>
"@

[System.IO.File]::WriteAllText($htmlPath, $htmlTemplate, $utf8NoBom)

# Quick verification
$stripped = [regex]::Replace($finalReadme, '\$`[^`]+`\$', "")
$bareDollars = [regex]::Matches($stripped, '\$').Count
$tblRefs = [regex]::Matches($draft, 'Table 1').Count
$figCount = [regex]::Matches($htmlTemplate, '<figure>').Count
Write-Host "Synced README.md (bare `$: $bareDollars) and built paper/draft.html ($figCount figures, Table 1 refs: $tblRefs)"
