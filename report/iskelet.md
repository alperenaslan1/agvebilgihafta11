# Rapor iskeleti (6–8 sayfa)

Metni kullanıcı yazar. Her başlığın altında yalnız konacak tablo, şekil ve kanıt dosyaları listelenir. Tablolar ve şekiller `python -m fliot.report_tables --results results --evidence evidence --data data/processed --out report` ile üretilir.

## 1. Amaç

- Tablo: yok. Kısa problem tanımı için `data/processed/meta.json` sınıf dağılımı (8 sınıf).
- Şekil: `report/figures/partition_heatmap_a0.1.png` (istemci başına sınıf dağılımı, α=0.1).
- Kanıt: araştırma sorusu ve hipotez, `docs/superpowers/specs/2026-11-26-fl-iot-fedprox-design.md` bölüm 5.8 (S2 hipotezi).

## 2. Tasarım

- Şekil: `docs/architecture.svg` (3 zon, IP planı, fw `.254`, trafik akışı, 5 numaralı kontrol noktası).
- Tablo: zon ve IP planı (README 6.1).
- Tablo: güvenlik kontrol noktaları ve kanıtları (README 6.2).
- Tablo: tasarım gerekçeleri, her ayarın nedeni (README 6.3, gateway tablosu).
- Tablo: deney tasarımı: R=30, E=2, batch 256, SGD lr=0.05 momentum=0.9, N=10, α ∈ {0.1, 0.5, 1.0} ve iid, seed {0, 1, 2}, μ ∈ {0.001, 0.01, 0.1}.
- Kanıt: veri hattı (T=10, stride=10, 39 öznitelik, 0.7/0.1/0.2 tabakalı bölme).

## 3. Uygulama

- Tablo: sabit sürümler (`requirements.txt`), flwr 1.45.0 TLS ve auth bayrakları (README 6.4).
- Kanıt: tekrarlanabilir komut listesi ve ekran görüntüleri: kurulum, `fliot.data`, `fliot.partition`, `run_sweep.sh`, `fliot.onnx_bench`, `run_demo.sh up`.
- Ekran görüntüsü: `docker compose -f deploy/docker-compose.yml ps` (zonlar, IP'ler, sağlıklı servisler).
- Ekran görüntüsü: `docker exec fw iptables -L FORWARD -v -n` (varsayılan DROP, iki izin kuralı).
- Kanıt: flwr 1.45'in tek portlu HTTP/1.1 yapısı ve gateway yol ayrımı (`deploy/gw/nginx.conf`).
- Kanıt: `results/timings.csv` (koşu süreleri).

## 4. Bulgular

- Tablo: `report/tables/scenarios.md`, beklenen/gerçekleşen tablosu (S1–S8, sonuç ve kanıt sütunlarıyla).
- Tablo: `report/tables/main_results.md` (model, strateji, μ, şema; test acc ve macro-F1 ortalama ± std; son 5 tur std; hedefe tur).
- Tablo: `report/tables/mu_sweep.md`; kanıt: `results/mu_star.json` (μ* validation macro-F1 ile).
- Tablo: `report/tables/onnx.md`; kanıt: `results/onnx/benchmark.csv`, `results/onnx/parity.json`.
- Şekil: `report/figures/curves_<model>_<şema>.png` (tur başına macro-F1 eğrileri; S1 ve S2).
- Şekil: `report/figures/onnx_latency.png` (FP32 ve INT8 gecikme).
- S4 kanıtı: `evidence/s4.json`, `evidence/s4_run.log`, `evidence/s4_superlink.log`.
- S5 kanıtı: `evidence/s5.json`, `evidence/s5_rogue-nocert.log`, `evidence/s5_rogue-nokey.log`, `evidence/s5_fleet_gw.log`.
- S6 kanıtı: `evidence/s6.json`, `evidence/s6_tls.pcap`, `evidence/s6_insecure.pcap`, Wireshark ekran görüntüsü (`POST /v1/fleet/` yalnız TLS'siz pcap'te okunur).
- S8 kanıtı: `evidence/s8.json`, `evidence/s8_predict.log` (p50, p95), `evidence/s8_internet.log`, `evidence/s8_control_from_edge.log`, `evidence/s8_fw_forward.log`, `evidence/s8_fw_drops.log`.
- Hipotez tutmayan sonuçlar, olduğu gibi raporlanır.

## 5. Sınırlılıklar

- Merkezi scaler (yalnız train'den hesaplanır, istemci başına scaler yok).
- `mean_label_run_length` bulgusu: her pcap CSV tek etiketli; zamansal sıra doğrulanmadı, GRU pencereleri dosya içi sırayı korur. Kanıt: `data/processed/meta.json`.
- Küçük sınıflar: Web (~2.5 bin pencere) ve BruteForce (~1.3 bin pencere). Kanıt: `data/processed/meta.json` içindeki `class_counts`.
- Uygulama konteynerinde kalan NET_ADMIN: yalnız rota adımında kullanılır, sonra `setpriv` ile bırakılır; fw konteyneri root + NET_ADMIN çalışır. Kanıt: `deploy/bin/entrypoint.sh`.
- Tek laptop CPU'su; tarama geliştirmeyle eşzamanlı koştu, süre ölçümlerinde gürültü var. Kanıt: `results/timings.csv`.
- INT8'e çevrilen op sayısı: GRU'da yalnız son FC başı nicemlenir, GRU çekirdeği FP32. Kanıt: `results/onnx/benchmark.csv`, `results/onnx/parity.json`.
- Açık kaynak flwr Control API'si kimlik doğrulamasızdır; gateway ve loopback yayınıyla hafifletilir.
- μ* validation üzerinde seçilir; agg zonunun internet çıkışı vardır; SuperNode'lar tüm `data/processed` dizinini bağlar.
- Pencere düzeyinde bölme: aynı yakalamanın komşu pencereleri train/val/test'e dağılabilir; mutlak skorlar iyimserdir (göreli FedAvg–FedProx kıyası etkilenmez). Kanıt: `src/fliot/data.py` `prepare`.
- inf/NaN içeren pencereler atılır ve `meta.json`'da sayılmaz.
- S5'te anahtarsız düğüm reddi kanıtlandı; kayıtlı olmayan ama geçerli bir anahtarla bağlanma denenmedi. inference konteynerinin dışarı 443 denemeleri fw'de düşer (kaynak belirlenmedi). Kanıt: `evidence/s8_fw_drops.log`.

## 6. Sonuç

- Tablo: `report/tables/scenarios.md` (8 senaryo satırı; geçen ve başarısız sayısı `sonuc` sütunu sayılarak yazılır).
- Referans: `report/tables/main_results.md` ve `report/tables/onnx.md` anahtar sayıları.
- Kanıt: hipotezlerin (S2, S3) desteklenip desteklenmediği, ilgili eğri ve tablo.

## 7. Kaynakça

- McMahan et al., 2017: Communication-Efficient Learning of Deep Networks from Decentralized Data (FedAvg).
- Li et al., 2020: Federated Optimization in Heterogeneous Networks (FedProx).
- Neto et al., 2023: CICIoT2023: A real-time dataset and benchmark for large-scale attacks in IoT environment.
- Flower (flwr 1.45.0): dokümantasyon ve makale (Beutel et al., 2020).
- ONNX Runtime: dokümantasyon.
