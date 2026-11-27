# 10 dakikalık demo senaryosu

Ön hazırlık (demodan önce, süreye dahil değil): Docker Desktop açık, `.venv` kurulu, `data/processed/` hazır, `results/` taraması bitmiş. Sıradaki iki komut çalıştırılmış olsun (onnx_bench, `results/onnx/` dosyalarını ve `mu_star.json` gerektirir; ardından report_tables onnx tablosunu ve şeklini üretir):

```bash
.venv/Scripts/python -m fliot.onnx_bench --results results --scheme a0.1 --seed 0
.venv/Scripts/python -m fliot.report_tables --results results --evidence evidence --data data/processed --out report
```

Docker için: İmajlar bir kez derlenmiş olsun (`bash scripts/run_demo.sh up` bir kez çalıştırılıp `down` ile kapatılabilir).

## 0:00–1:00 Mimari (1 dk)

- Göster: `docs/architecture.svg`.
- Anlat: 3 zon (10.10.0.0/24, 10.20.0.0/24, 10.30.0.0/24), fw her zonda `.254`, 5 güvenlik kontrol noktası, tek açık kapılar `:9092` ve `:8000`.
- Not: flwr 1.45 tek HTTP/1.1 portu kullanır; gateway Fleet ve Control yollarını ayırır.

## 1:00–3:00 Compose ayağa kalkar, TLS ve zonlar (2 dk)

```bash
bash scripts/run_demo.sh up
docker compose -f deploy/docker-compose.yml ps
docker exec fw iptables -L FORWARD -v -n
docker exec supernode-1 ip route
```

- Göster: demo CA ve 5 anahtar üretimi, `flwr supernode register` çıktısı, servis IP'leri.
- Göster: fw FORWARD zinciri (varsayılan DROP, iki ACCEPT kuralı).
- Göster: supernode-1'de varsayılan rota fw (`default via 10.10.0.254`); internete giden paket fw FORWARD DROP ile düşer.

## 3:00–6:00 Canlı birkaç turluk FL ve istemci düşürme (3 dk)

```bash
bash scripts/run_demo.sh s4
```

- Anlat: FedAvg, MLP, α=0.1, 5 SuperNode, 6 tur. 3. tur başında supernode-4 ve supernode-5 durdurulur.
- Göster: `evidence/s4_run.log` içinde `[ROUND n/6]` satırları ve `Received N results and M failures` satırı.
- Göster: `evidence/s4.json` (`passed: true`).
- Süre notu: düğüm kaybının algılanması 1–2 dk sürebilir. Canlı çalıştırmak riskliyse önceden alınmış kaydı oynatın ve yalnız log ile `s4.json` gösterin.

## 6:00–8:00 Yetkisiz düğüm reddi ve pcap (2 dk)

```bash
bash scripts/run_demo.sh s5
docker logs fleet-gw | grep -E "10\.10\.0\.6[67]"
```

- Göster: rogue-nocert TLS doğrulama hatası (`CERTIFICATE_VERIFY_FAILED`), rogue-nokey için 401/412 ret yanıtları, 2xx sayısı 0.
- Göster: Wireshark'ta `evidence/s6_insecure.pcap` içinde açık metin `POST /v1/fleet/` ve protobuf gövdesi; `evidence/s6_tls.pcap` içinde yalnız TLS kayıtları.
- Not: `bash scripts/run_demo.sh s6` iki kez `down`/`up` yapar ve uzun sürer; canlıda çalıştırılmaz, önceden üretilmiş `evidence/s6_*.pcap` dosyaları açılır.

## 8:00–10:00 ONNX tahmin ve benchmark (2 dk)

```bash
bash scripts/run_demo.sh s8
.venv/Scripts/python -m fliot.report_tables --results results --evidence evidence --data data/processed --out report
```

- Göster: `evidence/s8_predict.log` (200 istek, p50 ve p95 gecikme), `evidence/s8_internet.log` (internet başarısız), `evidence/s8_fw_drops.log` (FW-DROP satırları).
- Göster: `report/tables/onnx.md` ve `report/figures/onnx_latency.png` (FP32 parity, INT8 doğruluk kaybı ve gecikme).
- Göster: `report/tables/scenarios.md` (S1–S8 beklenen/gerçekleşen).
- Kapanış: `bash scripts/run_demo.sh down`.

## Yedek video

Demo akışı OBS ile kaydedilir: `bash scripts/run_demo.sh up`, `s4`, `s5`, `s6`, `s8`, `down` sırasıyla tek oturumda çekilir. Canlı demo sırasında Docker veya ağ sorunu çıkarsa kayıt oynatılır. Kayıt dosyası repoya eklenmez (boyut); teslimde ayrıca verilir.
