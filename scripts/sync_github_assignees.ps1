param(
    [string]$Repo = "rakaalpiansyah/IG-NAFNet-LLIE",
    [string]$Member1 = "nazwaym",
    [string]$Member2 = "",
    [string]$Member3 = "Sabillaagrn",
    [string]$Member4 = "zalfa455",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

# Query accepted repository collaborators before issuing assign edits.
$collabJson = gh api "repos/$Repo/collaborators"
if ($LASTEXITCODE -ne 0) {
    Write-Error "Failed to list collaborators for $Repo"
    exit 1
}
$accepted = @{}
foreach ($entry in ($collabJson | ConvertFrom-Json)) {
    $accepted[$entry.login] = $true
}

$roleMap = @(
    @{ Role = "Anggota 1 (role:data-niqe)";         User = $Member1; Issues = @(7, 8, 9) },
    @{ Role = "Anggota 2 (role:inference-service)"; User = $Member2; Issues = @(10, 11, 12) },
    @{ Role = "Anggota 3 (role:streamlit-ui)";      User = $Member3; Issues = @(13, 14, 15) },
    @{ Role = "Anggota 4 (role:visual-analytics)";  User = $Member4; Issues = @(16, 17, 18) }
)

$readyMembers = @()
foreach ($slot in $roleMap) {
    $user = $slot.User.Trim()
    if ([string]::IsNullOrWhiteSpace($user)) {
        Write-Warning "$($slot.Role): username not provided yet. Pass -Member2 <github_username> once invite is accepted."
        continue
    }
    if (-not $accepted.ContainsKey($user)) {
        Write-Warning "$($slot.Role): @$user has not accepted the collaborator invitation yet. Skipping."
        continue
    }
    $readyMembers += $user
    foreach ($issueNum in $slot.Issues) {
        if ($DryRun) {
            Write-Host "[DryRun] gh issue edit $issueNum --repo $Repo --add-assignee $user"
        } else {
            gh issue edit $issueNum --repo $Repo --add-assignee $user
            if ($LASTEXITCODE -ne 0) {
                Write-Error "Failed assigning issue #$issueNum to @$user"
                exit $LASTEXITCODE
            }
            Write-Host "Assigned #$issueNum -> @$user"
        }
    }
}

# Issue #6 is shared across all accepted team members.
if ($readyMembers.Count -gt 0) {
    $joined = $readyMembers -join ","
    if ($DryRun) {
        Write-Host "[DryRun] gh issue edit 6 --repo $Repo --add-assignee $joined"
    } else {
        gh issue edit 6 --repo $Repo --add-assignee $joined
        if ($LASTEXITCODE -ne 0) {
            Write-Error "Failed assigning shared issue #6 to $joined"
            exit $LASTEXITCODE
        }
        Write-Host "Assigned shared issue #6 -> $joined"
    }
} else {
    Write-Host "No accepted team collaborators available yet to assign to Issue #6."
}
