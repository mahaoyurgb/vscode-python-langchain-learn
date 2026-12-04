# 一键启动 Milvus + Attu（配置就在本目录，不依赖其他文件夹）
Set-Location $PSScriptRoot
docker compose up -d
docker compose ps
Start-Process "http://localhost:3000"