# Nightmare Training Lab

Yerel Python / Reflex arayüzü. **Varsayılan hazırlık modunda eğitim ve final değerlendirmesi başlatılamaz.** Canlı Ajan sekmesindeki model izleyici ayrı açıktır: 1–20 adım/sn hız, 1–10 episode hedefi ve 100–5.000 adım sınırı seçilebilir; öğrenme yapmaz. Gerçek Crafter oyunu, kayıtlı videolar, canlı donanım takibi ve mevcut logları inceleme açıktır. Eğitim kodu mevcut `.venv-wsl` ortamını kullanacak şekilde hazırlanmıştır. UI bağımlılıkları ayrı `/home/atak6/.venvs/nightmare-dashboard` ortamındadır.

## Açılış

PowerShell:

```powershell
cd C:\Users\atak6\Downloads\Dream
.\dashboard\start.ps1
```

Eğitim ve final değerlendirmesi düğmelerini açmak için `.\dashboard\start.ps1 -Training` kullanın.

Arayüz: http://localhost:3050

Sol menüde **Türkçe / English** anahtarı bulunur; dil seçimi tarayıcıda saklanır.
Oyunun görüntüsüne tıklayıp WASD/yön tuşlarıyla oynayın. Space/E etkileşim,
Q uyku, R yeni dünya, Esc klavye odağını bırakır. Tam kontroller, kayıt adlarının
anlamları, video kaynağı ve sekmelerin farkı için [UI_GUIDE.md](UI_GUIDE.md).

Sağlık kontrolü: http://localhost:8050/lab/health

İlk production derlemesi birkaç dakika sürebilir. Terminalde `App Running` mesajını bekleyin. Sunucu terminalini açık tutun. Uygulamayı kapatmadan önce çalışan GPU run'ını panelden durdurun; checkpoint kaydının bitmesini bekleyin.

Windows `3050` portunu ayırmışsa ve `8050/lab/health` yanıt veriyorsa, derlenmiş arayüzü başka bir porttan sunabilirsiniz. Proje kökünden bir WSL Ubuntu terminalinde çalıştırın.

```bash
cd dashboard/.web
"$HOME/.local/share/reflex/bun/bin/bun" run prod --port 3150
```

Bu arayüz mevcut backend'e bağlanır. [Eğitim Merkezi'ni açın](http://localhost:3150/training/).

## Sunum için

1. **Crafter Arena:** `Yeni dünya` ile gerçek Crafter ortamını açın. Yönler, etkileşim, uyku ve 17 aksiyon kullanılabilir. `Rastgele ajan` eğitim almamış bir kontrol örneğidir.
2. Alt bölümde `Full-model hardware test · 5K steps · Batch 14 · Seed 0 · Trial 1` seçin (Türkçe dilinde `Tam model donanım testi`). Policy videosu mevcut 5K eğitiminden gelir; oynat düğmesine basın. Diskteki adı `crafter_memory_batch14_actual_01` olarak korunur.
3. Solda **Canlı Ajan / Live Agent** sekmesinde 5K / Batch 14 modelini, hız/episode/adım sınırını seçip **Seçili ajanı izle** düğmesine basın. GPU üzerinde öğrenme yapmadan yeni oyun oynatır. Ortadaki görüntünün iki yanında ödül/ceza, episode, sağlık/su/yiyecek/enerji ve envanter vardır. **Duraklat**, **Tek adım ilerle**, adım kaydırıcısı ve **Canlıya / sona dön** ile inceleyin. Yeni demolarda her adım kaydedilir; tamamlanan kayıtlar model yeniden yüklenmeden oynatılabilir. Sayfayı açmak veya model seçmek otomatik çalıştırmaz.
4. **Run Arşivi:** gerçek YAML config, policy videoları ve PNG grafik dışa aktarma.

5. **Sunum & Proposal:** orijinal HTML'in 11 slaytı ve orijinal iki sayfalık PDF uygulama içinde açılır. HTML'in konuşmacı notları da gereksinim incelemesinde okundu; kaynak belgeler değiştirilmedi.

Manuel oyun / rastgele ajan, eğitim sırasında oynayan ajan ve checkpoint değerlendirmesi farklı modlardır. Her biri arayüzde etiketlidir. Donanım kartları ve üstteki run seçici yalnızca Eğitim Merkezi'ndedir. Canlı Ajan kendi model/kayıt seçimini, Arena video seçimini, Arşiv kendi kayıt seçimini gösterir; Deney & Hazırlık ve Sunum'da genel telemetri/run seçici yoktur. Eğitim sayfasında anlık VRAM ve GPU kullanımı aygıt toplamıdır; RAM, disk ve son 180 donanım örneği de gösterilir. Yaklaşık 1 saniye yenileme hedeflenir.

## Eğitim

**Eğitim Merkezi** 100K bütçesiyle açılır. Form, tamamlanmış final checkpoint'lere göre sıradaki seed ve yöntemi seçer. Her seed için önce DreamerV3 baseline, sonra Nightmare Training çalıştırılır. Seed 1 ve Seed 2 için **Sıradaki seed’i onayla** düğmesi gerekir. Koşu **Eğitimi başlat** düğmesiyle başlar. Diğer bütçeler 300, 1K, 5K ve 20K'dır.

`NIGHTMARE_ALLOW_RUNS=0` hazırlık modu eğitim ve final değerlendirme düğmelerini ve servis çağrılarını kilitler. `-Training`, bu başlatma oturumu için `NIGHTMARE_ALLOW_RUNS=1` kullanır. `NIGHTMARE_ALLOW_DEMOS` checkpoint izleme demosunu ayrı yönetir.

- Normal baseline: resmi Crafter model boyutu, train ratio 512, replay kapasitesi 20K, tek ortam, CUDA ve preallocation kapalı.
- `Küçük model` ana deney için kullanılmaz. Upstream `debug` modelini, ratio 8 ve kısa sekansları kullanır. Altyapı smoke testi içindir.
- Yeni worker Crafter ortam seed'ini de config seed'ine bağlar. Upstream Crafter config'i bunu kendiliğinden yapmıyor. Eski pilotların seed protokolü değişmez.
- GPU için aynı anda bir panel run'ı kabul edilir. Başka araçların başlattığı GPU işleri otomatik yönetilmez; aygıt toplam GPU kullanımı üstte gösterilir.
- Başlatılan her run yeni `logs/ui_*` klasörüne yazılır. Eski loglar ve checkpoint'ler yeniden kullanılmaz veya üzerine yazılmaz.
- Eğitim başlangıçta bir 0. adım checkpoint'i, ardından yaklaşık 10 dakikada bir checkpoint yazar. Beklenmedik bir Windows kapanışından sonra `ckpt/latest` son kaydı gösterir. Terminalde görünen son adım, checkpoint'te kayıtlı adımdan ileride olabilir. Eğitim Merkezi'ndeki **Eğitimi başlat** düğmesi yeni bir koşu açar.
- Durdurma SIGTERM ile istenir. Worker, uygun eğitim checkpoint'ini kaydeder; bu sırada durum kısa süre `running` kalabilir. Durdurma düğmesine tekrar basmak ikinci sinyal göndermez.
- Başlangıçta en az 8 GiB boş disk ve 3 GiB kullanılabilir WSL RAM aranır. İzleyici RAM 2 GiB veya disk 5 GiB altına inerse durdurma ister. Bu eşikler uzun koşunun başarılı olacağını garanti etmez.

Crafter'da iki yöntem de `policy.unimix = 0.01` ve `agent.imag_loss.actent = 0.0003` kullanır. Aksiyonlar, öğrenilen policy'nin %99'u ile eşit olasılıklı dağılımın %1'inin karışımından örneklenir. `actent`, actor eğitimindeki entropi bonusunun katsayısıdır. Nightmare'in %25 kotası hayali rollout başlangıçlarına uygulanır.

Run klasörü:

| Dosya | İçerik |
|---|---|
| `job.json` | Tam komut, PID, seed, batch, bütçe, yöntem, süre ve çıkış durumu |
| `terminal.log` | Tam stdout/stderr; panelde son 100 satır, tamamı için bağlantı |
| `metrics.jsonl`, `scores.jsonl` | Upstream metrikler |
| `live.png`, `live.json` | Gerçek driver gözlemi; en çok 4 FPS yazma, panelde yaklaşık 1 saniye yenileme |
| `step_metrics.jsonl` | Örneklenen gerçek ortam ödülü, sağlık/achievement katkısı ve pozitif/negatif toplam |
| `episodes.jsonl` | Tamamlanan episode uzunluğu, terminal etiketi, achievements |
| `resources.csv` | Yaklaşık 2 saniyelik WSL RAM, süreç ağacı RSS, disk, aygıt VRAM ve GPU kullanımı |
| `final_state.json` | Eğitimde son adım, optimizer çağrıları ve checkpoint |
| `worker_result.json` | Kesin gözlenen adım, süre ve çıkış kodu |
| `dashboard_summary.png` | İstenirse oluşturulan reward/loss grafiği |

Upstream train döngüsü korunur. `dreamerv3/agent.py` içinde varsayılanı kapalı Nightmare dalı eklendi; RSSM/encoder/decoder mimarisi, optimizer ve world-model loss'ları değiştirilmedi. Wrapper gerçek kare/episode/ödül bileşenlerini toplar, oyun seed'ini bağlar, ölüm etiketli replay kullanır ve son checkpoint'i kaydeder. Eğitim gözlemi 64×64, manuel demo 256×256'dır. Bunlar gerçek ortam kareleridir; imagined decoder görüntüleri değildir.

## Araştırma durumu

Seed 0 baseline ve Nightmare 100K koşuları tamamlandı. [Seed 0 sonuçları](../README.md#current-status) ana proje sayfasında. Gerçek ölümden önceki beş kayıt geriye dönük olarak işaretlenir. Terminal gözlemi ve time-limit bitişi hedeflenmez. Etiketler chunk ve episode sınırlarında korunur. Checkpoint dosyalarından önce kaydedilmiş chunk'lar için label overlay kullanılır. World-model minibatch örnekleyicisi değişmez.

Imagination için aynı minibatch içindeki uygun durumlar, yerine koyarak örneklemeyle slotların %25'ini doldurur. Uygun aday yoksa bu slotlar da normal başlangıç durumlarıyla doldurulur. Geri kalan %75 normal replay başlangıçlarıdır ve bunlar da tehlike etiketi taşıyabilir. Bu nedenle `targeted_fraction` ile `selected_danger_fraction` ayrı loglanır. Seed 0 Nightmare koşusunda kayıtlı ortalama hedefli örnekleme oranı %24,96, fallback oranı %0,04 oldu.

**Önemli uygulama ayrıntısı:** upstream replay-value loss, bootstrap return'lerini orijinal sırada bekler. Resampled imagination return'leri doğrudan `reshape` edilmez; orijinal indekslere scatter/mean ile hizalanır. Seçilmeyen replay konumları kendi critic değerinden bootstrap alır. Loss formülleri ve katsayıları aynı kalır; bu bootstrap muhasebesi başlangıç dağılımı değişikliğinin parçasıdır ve pilotta ayrıca incelenmelidir. Ayrıntılar `READINESS.md` içindedir.

Yeni episode kayıtlarından hesaplanan Achievement Score, 22 achievement'in episode başarı yüzdeleri için `exp(mean(log(1 + success_percent))) - 1` biçimindedir. Reward grafiği bu skor değildir. Ölüm oranı terminal ile biten episode / tamamlanan episode; ortalama uzunluk reset hariç çevre aksiyonu sayısıdır. Devam eden episode bu değerlere girmez. Eğitim episode'ları ve checkpoint değerlendirmesi `job.json` içinde ayrı etiketlenir. Bunlar final benchmark protokolünün yerine geçmez.

**Deney & Hazırlık** sayfası iki adet 20K pilot, altı adet 100K ana eğitim ve altı adet 30-episode final değerlendirmesi için 14 taslak görev hazırlar. Manifest `.runtime/experiment_manifest.json` içine yazılır, source hash'leri eklenir; kuyruk veya süreç başlatılmaz. Değerlendirme komutu ancak ilgili checkpoint mevcut olduğunda çözümlenebilir.

Analiz kodu aynı batch/replay/model/loss/ortam koşullarını ve üç eşleşmiş seed'i denetler. Eğitim Achievement Score ile 30 bölümlük final-policy sonuçları ayrı raporlanır. Tam veriden seed düzeyinde eşleşmiş bootstrap ile JSON/CSV/PNG raporları hazırlanır. Üç seed ile elde edilen güven aralıklarının çözünürlüğü düşüktür.

## Yeniden kurulum ve doğrulama

WSL Ubuntu:

```bash
cd /mnt/c/Users/atak6/Downloads/Dream
bash dashboard/install.sh
/home/atak6/.venvs/nightmare-dashboard/bin/python dashboard/prepare.py
/home/atak6/.venvs/nightmare-dashboard/bin/python -m pytest dashboard/tests -q
./.venv-wsl/bin/python -m unittest dashboard.tests.test_nightmare -v
```

Kurulumda `unzip` sistem paketi gerekir. Sabitlenen UI paketleri `requirements.lock.txt` içinde; eğitim bağımlılıkları `setup/requirements-crafter-rtx50.lock.txt` içinde ayrı tutulur.

Bağlı Browser oturumu olmayan ortam için isteğe bağlı yerel UI doğrulaması:

```bash
.tools/uv pip install --python /home/atak6/.venvs/nightmare-dashboard/bin/python -r dashboard/requirements-test.txt
/home/atak6/.venvs/nightmare-dashboard/bin/python -m playwright install chromium
# Chromium sistem kütüphaneleri de kurulu olmalı.
/home/atak6/.venvs/nightmare-dashboard/bin/python dashboard/validate_ui.py
```

`validate_ui.py` oyun kontrollerini, videoyu, beş sekmeyi, VRAM ekranını, belgeleri, PNG dışa aktarmayı ve taslak hazırlamayı sınar; GPU run başlatmaz. `--launch` artık reddedilir. Mekanizma testleri CPU üzerinde sentetik replay geçişleri ve JAX fonksiyonlarıyla çalışır; environment rollout veya optimizer eğitimi yapmaz. Analiz testlerindeki sentetik sonuçlar yalnızca pytest'in geçici dizinlerinde bulunur, gerçek loglara veya arayüze taşınmaz.

Yerel ekran görüntüleri `dashboard/.runtime/` içindedir. Run verileri ve derleme dosyaları Git dışında tutulur. Sunucu yerel kullanım içindir; kullanıcı doğrulaması bulunmaz.

Teknik kaynaklar: [Reflex background events](https://reflex.dev/docs/events/background-events/), [Reflex API transformer](https://reflex.dev/docs/api-routes/overview/), [DreamerV3 kaynak kodu](https://github.com/danijar/dreamerv3).
