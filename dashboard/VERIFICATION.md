# Hazırlık doğrulaması — 2 Kasım 2026

**Ana eğitimler başlatılmadı.** Önceki hazırlık güncellemelerinde GPU değerlendirmesi de yapılmadı. Son GPU onarımında kullanıcı kısa doğrulama koşusuna ayrıca izin verdi; 5K checkpoint'ten 1.000 adımlık inference demosu 115,46 saniyede başarılı tamamlandı. Bu bir 100K eğitim veya final benchmark değildir. Önceki 300-adımlık smoke kayıtları yeni Nightmare uygulamasının entegrasyon kanıtı değildir.

| Kontrol | Sonuç ve kapsam |
|---|---|
| HTML sunumu | 11 slaydın bütün metni ve konuşmacı notları okundu; kaynak değiştirilmedi |
| Proposal PDF | 2 sayfanın tamamı ve Figure 1 okundu/render edildi; kaynak değiştirilmedi |
| Arayüz | Açık tema; beş sekme; gerçek Crafter; sağ/sol skor ve ödül panelleri |
| Donanım | Windows sürücü güncellemesinden sonra WSL GPU kontrolü çöktü; onaylı tam WSL yeniden başlatmasıyla düzeldi. WSL NVIDIA-SMI ve JAX CUDA hesaplaması geçti. Eksik ölçüm sıfır diye grafiğe yazılmaz. |
| Arayüz testi | Gerçek oyun hareketi, rastgele ajan aç/kapat, kayıtlı policy oynatma, JSON taslağı, sonuç denetimi, PNG ve belgeler |
| JavaScript | Tarayıcı testinde yakalanan page error listesi boş |
| Çalıştırma kilidi | UI düğmeleri disabled; API health `execution_enabled: false`; servis katmanı spawn öncesinde reddediyor |
| Deney taslağı | 2 pilot + 6 ana eğitim + 6 final değerlendirmesi = 14 görev; `draft`, çalıştırılmadı |
| UI/analiz birim testleri | `21 passed, 1 skipped`; skip, JAX testlerinin ayrı training venv'de çalışması nedeniyle |
| CPU mekanizma testleri | Ayrı training venv ile 8 test geçti; eğitim yapılmadı |

CPU mekanizma testleri: tam beş pre-death durum; terminal gözlemin dışlanması; timeout/episode sınırı; chunk sınırı; eviction; checkpoint label overlay; baseline replay alan sözleşmesi; %25 quota/fallback; resampled return hizalaması/gradyanı; log-only ödül bileşenleri; config bayraklarının Agent oluşturmadan parse edilmesi.

Son arayüz değişiklikleri: solda kalıcı Türkçe/English seçimi; gerçek oyunda
odakla sınırlı klavye kontrolü; config tabanlı okunabilir run/video etiketleri;
kayıt kaynağı ve sekmelerin amacı için iki dilde açıklamalar. Orijinal run adları
ve dosyaları korunur. `validate_controls.py` tarayıcıda hareket/etkileşim/üretim
tuşlarını, Space kaydırma engelini, Ctrl tuşlarının dışlanmasını, Esc ile odağı
bırakmayı, R ile sıfırlamayı, dil kalıcılığını ve mevcut video oynatmayı kontrol eder.
Kanıt: `.runtime/controls_validation.json` ve `*_bilingual_*.png`,
`arena_keyboard_en.png`, `arena_keyboard_tr.png`.

Analiz testleri: gerçek oyunun ödül bileşenleri; score 0/100 uçları; seed düzeyinde paired bootstrap; çalıştırmadan taslak oluşturma; kilitli launch'un süreç başlatmaması; eksik gerçek verinin final sonuç sayılmaması. Tam JSON/CSV/PNG rapor yolu **yalnızca pytest geçici dizinlerindeki sentetik fixture'larla** sınandı. Bu sentetik veriler gerçek loglara veya arayüze eklenmedi. Eşleşmeyen model/loss ayarlarının reddedilmesi de sınandı.

## Tekrarlanabilir kontroller

### Model izleyici güncellemesi

Arena'nın üstünde ayrı checkpoint seçici ve canlı izleme paneli vardır. Eğitim ve
final değerlendirme kilidi korunurken, kullanıcı **Seçili ajanı izle** düğmesiyle
en fazla 1.000 adımlık `eval_only` demosu açabilir. Sayfayı açmak veya model seçmek
demo başlatmaz. Son onarım doğrulamasında gerçek model inference çalıştırıldı.
Üç yeni test checkpoint listesini, yalnızca bounded eval yönlendirmesini, eğitim
ve final eval kilidinin korunmasını ve GPU ön kontrolü hatasında spawn yapılmamasını
doğrular. Windows sürücü güncellemesi sonrasındaki WSL GPU hatası, kullanıcı
onayıyla tam WSL yeniden başlatılarak giderildi. Aynı altı Langfuse servisi geri
açıldı; web HTTP 200 ve altyapı sağlık kontrolleri doğrulandı. Gerçek demoda
1.000 adım, 5 tamamlanan episode, returncode 0, değişen canlı kareler ve kaynak
checkpoint'in korunması doğrulandı. Eğitim metriği üretilmedi. Tüm aygıt VRAM
tepesi 10,33 GiB; kaynak CSV 61 örnek içerir. API `demo_enabled: true` yalnızca
izin durumudur; gerçek çalışma kanıtı `.runtime/gpu_model_demo_validation.json`.
Son arayüz testinde telemetri sadece Eğitim Merkezi'nde; Deney ve Sunum sekmelerinde
genel donanım kartı veya run seçici olmadığı da doğrulandı.

```bash
cd /mnt/c/Users/atak6/Downloads/Dream
/home/atak6/.venvs/nightmare-dashboard/bin/python -m pytest dashboard/tests -q
./.venv-wsl/bin/python -m unittest dashboard.tests.test_nightmare -v
/home/atak6/.venvs/nightmare-dashboard/bin/python dashboard/validate_ui.py
```

Bu üç komut training run başlatmaz. UI testi manuel/rastgele Crafter oyununa aksiyon gönderir ve önceki videoyu oynatır. `validate_ui.py --launch` reddedilir.

Son ekran görüntüleri `.runtime/arena_light.png`, `training_light.png`, `experiments_light.png`, `artifacts_light.png`, `documents_light.png` içindedir. Tüm terminal stdout/stderr çıktıları geliştirme sırasında gösterildi. Manifest `.runtime/experiment_manifest.json` içinde incelemeye açıktır; komut yazılması çalıştırılması değildir.

## Henüz doğrulanmayanlar

- Yeni learner dalının gerçek training döngüsünde çalışması ve performansı.
- 20K replay kapasitesinde uzun süreli RAM/VRAM/disk kararlılığı.
- Yeni 30-episode evaluator'un uçtan uca tamamlanması.
- 100K × 3 seed sonuçları, confidence interval veya yöntem üstünlüğü.

Bu yüzden “her şey deneysel olarak hazır ve kanıtlandı” denmiyor. **Arayüz ve kod hazırlığı tamamlandı; birim/UI kontrolleri geçti; eğitim entegrasyonu ve pilot doğrulaması kullanıcı daha sonra izin verdiğinde yapılmalı.** Tam teknik kapsam ve sınırlamalar `READINESS.md` içindedir.

Önceki arayüz sürümünün raporu `.runtime/VERIFICATION_previous.md` olarak korundu. RSSM/encoder/decoder, core replay/train/eval dosyaları ve eğitim bağımlılıkları değiştirilmedi. `dreamerv3/agent.py` ve `configs.yaml` içine kapalı varsayılanlı Nightmare dalı eklendi; eski kopyalar `.runtime/backups/` içinde.
