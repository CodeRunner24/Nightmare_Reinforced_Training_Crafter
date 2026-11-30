# Nightmare Training: hazırlık ve proposal uyumu

2 Kasım 2026. **Ana eğitimler başlatılmadı.** GPU arızasının onarılması için kullanıcı kısa doğrulama koşusuna ayrıca izin verdi: 5K Batch 14 checkpoint'inden 1.000 adımlık inference demosu 115,46 saniyede başarılı tamamlandı; canlı görüntü arayüzde değişti, kaynak checkpoint korundu. WSL NVIDIA-SMI ve JAX CUDA hesaplaması geçti. Varsayılan `NIGHTMARE_ALLOW_RUNS=0` eğitim ve final değerlendirme servis çağrılarını ve düğmelerini engeller. Ayrı `NIGHTMARE_ALLOW_DEMOS=1` kullanıcı tıklamasıyla sınırlı inference demosuna izin verir. Bu kontrol, 20K pilot veya 100K eğitim karşılaştırmasının yerine geçmez. Kanıt: `.runtime/gpu_model_demo_validation.json`, `GPU_REPAIR.md`.

## Okunan materyaller

- `Erdem_Atak_CMP620_Nightmare_Training_Crafter_Game_Proposal_1.pdf`: iki sayfanın tamamı, Figure 1 ve kaynakça.
- `Nightmare Training — CMP620.html`: 11 slaydın tüm metni ve tüm `data-speaker-notes` konuşmacı notları.
- Mevcut `agent.py`, RSSM, replay/chunk/stream, Crafter adapter, train/eval döngüleri, checkpoint wrapper, UI ve testler.
- Yerel batch-12 ve batch-14 pilot artefaktları ayrı kapsamlarla korundu. Eski 5K verisi yeni 20K replay ana protokolünün kanıtı sayılmadı.

Kaynak PDF ve HTML değiştirilmedi. Erişim yolları: `/lab/documents/proposal` ve `/lab/documents/presentation`. HTML içindeki geçmiş durumu anlatan ifadeler orijinal sunum metnidir; yeni hazırlık durumunu bu rapor ve Deney & Hazırlık ekranı gösterir.

## Gereksinim eşleştirmesi

| Gereksinim | Hazırlanan parça | Doğrulama / sınır |
|---|---|---|
| Gerçek Crafter oyunu | Manuel/rastgele demo, 17 aksiyon, 22 achievement | Gerçek oyun adımları ve kare değişimi tarayıcıda doğrulandı |
| Açık tema | Beyaz kartlar, açık arka plan, okunabilir grafikler | Ekran görüntüleri görsel olarak kontrol edildi |
| Anlık VRAM | Yaklaşık 1 sn yenileme, GiB/yüzde çubuğu, GPU kullanımı, izleme penceresi tepe ve grafik | `nvidia-smi` aygıt toplamı; yalnızca Dreamer sürecine atfedilmez |
| tqdm benzeri ilerleme | Yüzde, adım/toplam, görsel çubuk, geçen/kalan süre, FPS | Tarihsel gerçek loglarla; yeni eğitim başlatılmadı |
| Oyun ödül/ceza HUD | Son reward, total return, pozitif/negatif bileşenler, min/max ve yaşam göstergeleri | Crafter kodundaki ödül denklemiyle kontrol edildi |
| Eğitim izleme | Gerçek kare, reward/penalty paneli, episode tablosu, toplam ve bileşen loss, katsayılar | Eski loglardaki metrikler okunur; kaydedilmemiş değerler `—` gösterilir |
| Son beş pre-death state | `DeathLabeledReplay` | Reset, timeout, chunk sınırı, eviction ve save/load birim testleri |
| %25 imagination slot | `dreamerv3/nightmare.py` ve Agent'ın açık/kapatılabilir dalı | JAX seçim, fallback ve gradyan/hizalama testleri; gerçek training testi yapılmadı |
| Aynı world model | Aynı encoder/RSSM/decoder, optimizer, reward ve model loss formülleri | Kaynak diff incelendi; danger etiketi encoder/policy gözlemi değildir |
| Eşleşmiş ana ayarlar | Batch 14, replay 20K, ratio 512, horizon 15, seeds 0/1/2, 100K | Komut/config parser testleri; ana deneyler çalıştırılmadı |
| 20K pilot | Baseline/Nightmare seed 0 için iki taslak komut | Taslak; çalıştırılmadı |
| Final-policy evaluation | 30 tamamlanan episode'da durma callback'i, eğitimden ayrı kayıt | Kod hazır; yeni 30-episode akışı çalıştırılmadı |
| %95 bootstrap | Üç seed üzerinde eşleşmiş percentile bootstrap | Sentetik geçici test verileriyle kontrol; gerçek sonuç yok |
| Karşılaştırma raporu | Protokol kontrolü, JSON/CSV/PNG, ayrı training ve final-eval metrikleri | Eksik veya eşleşmeyen veriyle sonuç üretilmez |
| Sunum ve proposal | Uygulama içinde iframe, ayrı sekme bağlantıları | Orijinal HTML/PDF HTTP 200; HTML başlığı iframe içinde görüldü |

## Ödülün gerçek anlamı

Crafter 1.8.3 kaynak kodu `crafter/env.py` içinde:

`reward = (health_t - health_previous) / 10 + new_achievement_bonus`

Bonus bu adımda en az bir yeni achievement açıldıysa +1, aksi halde 0'dır; aynı adımda birden fazla yeni achievement açılsa da kod tek +1 ekler. Sağlık kaybı negatif katkıdır; iyileşme pozitiftir. Ayrıca sabit bir ölüm cezası eklenmez. UI bunu değiştirmez ve kullanıcıya yeni reward shaping uygulanmaz.

Pozitif toplam, pozitif sağlık katkısı + bonus; ceza toplamı negatif sağlık katkısıdır. Aynı adımda yeni başarı ile sağlık kaybı birlikte olursa ikisi ayrı gösterilir; net reward içinde kaybolmaz. İkisinin toplamı episode return'üne eşittir (floating-point yuvarlaması dışında).

Öğrenme ekranındaki `train/loss/*`, optimizer loss, entropy, critic value ve normalized imagined return ortam ödülünden ayrıdır. Optimizer loss'ları minimize edilir; actor beklenen indirgenmiş getiriyi artırmaya yöneltilir. `policy loss` negatif olabilir. Gösterilen learner metrikleri log aralığındaki ortalamalardır; her ortam adımında anlık bir loss ölçümü değildir.

## Nightmare uygulamasının kesin kapsamı

1. Her gerçek ölümde terminal gözlemden önceki en fazla beş kayıt etiketlenir. Terminal gözlem etiketlenmez. Time-limit bitişi ölüm sayılmaz. Etiketleme episode ve worker sınırını geçmez.
2. World-model için replay sequence sampling değiştirilmez. Aynı eğitim minibatch'inde elde edilen posterior başlangıçlar kullanılır. Danger etiketi yalnızca ek training metadata'sıdır; model input'u veya decoder hedefi değildir.
3. Imagination başlangıç sayısı `B × K`, horizon `H` korunur. Slotların `floor(0.25 × B × K)` kadarı uygun danger adaylarından replacement ile seçilir. Geri kalan ordinary starts aynı havuzun rastgele alt kümesidir. Aday yoksa hedef slotlar da ordinary starts olur.
4. Bu uygulama global replay'deki bütün danger durumlarını ayrı bir buffer'da taramaz. Current minibatch'te hiç danger bulunmayan güncellemelerde hedeflenen pay sıfırdır. Pilotun ana kontrollerinden biri bu fallback sıklığıdır.
5. `targeted_fraction` kontrollü slot payıdır. `selected_danger_fraction`, ordinary seçimde doğal olarak gelen danger durumları da dahil toplam tehlikeli başlangıç payıdır. İkisinin aynı olması beklenmez.
6. Upstream replay-value loss orijinal sıralı bootstrap bekler. Resampled imagined return'ler yanlış konumlara doğrudan reshape edilmez: tekrarlar aynı kayda ortalanır, seçilen konumlara scatter edilir. Imagination'da seçilmeyen konumlar kendi critic tahmininden bootstrap alır. `bootstrap_coverage` loglanır. Loss fonksiyonunun formülü/katsayısı değiştirilmez; bu hedef hizalama ayrıntısı sampler değişikliğinin teknik bir sonucudur.

Bu seçenekler proposal'ın açıklamadığı ayrıntıları somutlaştırır; yeni bir başarı iddiası oluşturmaz. Özellikle current-minibatch havuzu, replacement, fallback ve replay-value bootstrap davranışı gerçek pilotta incelenmelidir. Yalnızca sampling satırını değiştirip eski bootstrap'ları yeniden şekillendirmek doğru olmazdı.

## Protokol ve raporlama

- Primary: tamamlanan **training episode** kayıtları üzerinden 22 achievement başarı yüzdesinin geometrik ortalaması: `exp(mean(log(1 + percent))) - 1`.
- Ek ölçümler: episode return, uzunluk, death-ending episode oranı, gerçek targeted/selected pay ve kaynak kullanımı.
- Final policy: her training checkpoint'i için ayrı 30 tamamlanmış episode; training metriğine karıştırılmaz.
- Her iki yöntemde aynı üç seed. Bootstrap aynı seed indeksini iki yöntemde birlikte seçer; episode sayısı bağımsız training seed sayısı gibi kullanılmaz.
- `run.steps` upstream Driver'ın adım sayacıdır; reset gözlemleri de bu sayaçta yer alır. Her iki yöntem aynı sayacı kullanır. Episode uzunluğu ise reset hariç oyun aksiyonlarını sayar; raporda bunlar birbirine karıştırılmaz.
- Üç seed ile güven aralıkları kaba ve belirsizdir. Otomatik istatistiksel anlamlılık veya yöntem üstünlüğü iddiası yapılmaz.
- Main analiz yalnızca tam 100K, batch 14, sequence 64, replay 20K, ratio 512, horizon 15, tam model ve eşleşmiş ayarlarla tamamlanan run'ları kabul eder. Aynı seed için birden fazla tam run varsa sessiz seçim yapmaz.
- 14.5 ± 1.6% / 1M değeri sunumda dış referanstır. 100K yerel baseline veya hedefe ulaşıldığı şeklinde raporlanmaz. Makale Fig. 6c'nin return göstermesi ile training achievement score ayrımı korunur.

## Henüz hazır olduğu iddia edilmeyenler

**Yeni learner/worker dalının gerçek training entegrasyonu, 20K replay RAM kararlılığı, 30-episode final evaluator'un uçtan uca çalışması ve 100K performansı çalıştırılarak doğrulanmadı.** Kullanıcının eğitim başlatmama talimatı nedeniyle bu kontroller yapılmadı. Bu nedenle durum “kod ve arayüz hazırlandı, birim/UI testleri geçti”; “bütün deneyler çalışır ve başarılı olduğu kanıtlandı” değildir.

Önce daha sonraki bir aşamada kısa entegrasyon doğrulaması, ardından 20K pilot; ancak bunlar başarılı olursa 100K ana koşular değerlendirilebilir. Mevcut hazırlık aşaması hiçbirini otomatik başlatmaz.

Kaynak değişiklikleri öncesi kopyalar `.runtime/backups/` içinde. Eski `.runtime/VERIFICATION_previous.md` raporu önceki arayüz sürümünün sınırlı smoke kanıtıdır; yeni Nightmare dalının kanıtı değildir.
