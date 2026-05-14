# run_paperless.ps1
# Script to run all Paperless-ngx services in separate windows

# DÃ¹ng $PSScriptRoot Ä‘á»ƒ luÃ´n láº¥y Ä‘Ãºng thÆ° má»¥c chá»©a file .ps1
# (khÃ´ng phá»¥ thuá»™c vÃ o CWD khi gá»i script)
$root = $PSScriptRoot

# Cáº¥u hÃ¬nh Ä‘Æ°á»ng dáº«n cho cÃ¡c dependencies (Ghostscript, Tesseract)
$gsPath = "C:\Program Files\PDF24\gs\bin"
$tesseractPath = "C:\Program Files\Tesseract-OCR"
$popplerPath = "C:\poppler\Library\bin"
if (Test-Path $gsPath) { $env:PATH = "$gsPath;" + $env:PATH }
if (Test-Path $tesseractPath) { $env:PATH = "$tesseractPath;" + $env:PATH }
if (Test-Path $popplerPath) { $env:PATH = "$popplerPath;" + $env:PATH }

$src = Join-Path $root "src"
$venv_python = Join-Path $root ".venv\Scripts\python.exe"
$venv_celery = Join-Path $root ".venv\Scripts\celery.exe"

Write-Host "Starting Paperless-ngx Services..." -ForegroundColor Cyan

# 0. Ensure Docker is running
Write-Host "[0/5] Checking Docker status..." -ForegroundColor Yellow
$dockerReady = $false
try {
    & docker info > $null 2>&1
    if ($LASTEXITCODE -eq 0) { $dockerReady = $true }
} catch { }

if (-not $dockerReady) {
    Write-Host "Docker is not running. Starting Docker Desktop..." -ForegroundColor Yellow
    Start-Process "C:\Program Files\Docker\Docker\Docker Desktop.exe"

    Write-Host "Waiting for Docker to be ready (this may take a minute)..." -ForegroundColor Yellow
    $timeout = 60
    while (-not $dockerReady -and $timeout -gt 0) {
        Start-Sleep -Seconds 5
        $timeout -= 5
        try {
            & docker info > $null 2>&1
            if ($LASTEXITCODE -eq 0) { $dockerReady = $true }
        } catch { }
        Write-Host "." -NoNewline
    }
    Write-Host ""
}

if (-not $dockerReady) {
    Write-Error "Docker failed to start in time. Please start it manually."
    exit 1
}

# 1. Start Redis via Docker
Write-Host "[1/5] Ensuring Redis is running via Docker..." -ForegroundColor Yellow
$redisCheck = docker ps -a --filter "name=paperless-redis" --format "{{.Names}}"
if ($redisCheck -eq "paperless-redis") {
    docker start paperless-redis
} else {
    docker run -d --name paperless-redis -p 6379:6379 redis
}
Write-Host "Waiting for Redis to initialize..." -ForegroundColor Yellow
Start-Sleep -Seconds 5

# 2. Run Migrations
Write-Host "[2/5] Running database migrations..." -ForegroundColor Yellow
Set-Location $src
& "$venv_python" manage.py makemigrations
& "$venv_python" manage.py migrate
& "$venv_python" manage.py collectstatic --no-input
Set-Location $root

# 3. Start Web Server
Write-Host "[3/5] Starting Web Server..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location $src; & '$venv_python' manage.py runserver" -WindowStyle Normal

# 4. Start Celery Worker (using solo pool for Windows compatibility)
Write-Host "[4/5] Starting Celery Worker..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location $src; & '$venv_celery' -A paperless worker -l info -P solo" -WindowStyle Normal

# 5. Start Document Consumer
Write-Host "[5/5] Starting Document Consumer..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location $src; & '$venv_python' manage.py document_consumer" -WindowStyle Normal

Write-Host "`nAll services started! Keep the terminal windows open." -ForegroundColor Cyan
Write-Host "You can access Paperless-ngx at http://localhost:8000" -ForegroundColor White
