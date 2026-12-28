# Annotates the frozen `pub use module::*;` re-exports in every lib.rs with
# #[allow(unused_imports)] so that Wave 0 (empty module stubs) compiles warning-free.
# Idempotent. Remove the attributes in Wave 4 once every module is populated.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)

$files = Get-ChildItem -Path (Join-Path $root 'crates') -Filter 'lib.rs' -Recurse
$files += Get-Item (Join-Path $root 'crates\three-addons\src\environments\mod.rs')

$count = 0
foreach ($f in $files) {
    $p = $f.FullName
    $c = [System.IO.File]::ReadAllText($p)
    $replacement = '#[allow(unused_imports)]' + "`r`n" + 'pub use $1::*;'
    $new = [regex]::Replace($c, '(?m)^pub use (\w+)::\*;[ \t]*$', $replacement)
    if ($new -ne $c) {
        [System.IO.File]::WriteAllText($p, $new)
        $count++
    }
}
Write-Host "annotated $count lib.rs files"
