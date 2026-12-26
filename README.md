# Voice Studio

Kaynak görünür (Source-Available), %100 yerel çalışan ses klonlama ve metin okuma (TTS) stüdyosu.  
Geliştirici: **Ömer Faruk Uysal** · [ouysal155@gmail.com](mailto:ouysal155@gmail.com)

## Özellikler

- **4 Seviyeli Model Seçici:** `Zayıf` (`OpenVoice V2 Lite`), `Orta 1` (`XTTS-v2`), `Orta 2` (`k2-fsa/OmniVoice`), `İleri` (`Chatterbox Studio`). İlk açılışta otomatik indirme yapmaz; yerel ve önbellekteki modelleri algılar, tek tıkla silme destekler.
- **Canlı İndirme Telemetrisi (SSE):** Gerçek `huggingface_hub` bayt/dosya ilerlemesi (`X / Y`, `%`, `MB/s`, `ETA`), iptal ve yeniden deneme.
- **İzole LoRA Profil Mimarisi:** Temel model (`models/base/omni_model_v1/`) salt okunur korunur; her yeni profil kendi `models/profiles/<ad>_v<sürüm>/` klasöründe `adapter.safetensors` ve `config.json` ile saklanır.
- **Ses Klonlama (Voice Lab):** Dosya yükleme (10–120 dk kayıtları otomatik 10 sn parçalara böler) veya mikrofon kaydı, otomatik ön işleme, kalite göstergesi (`İyi` / `Orta` / `Yetersiz`) ve **Geliştir** modu.
- **Ses Üretimi (TTS Studio):** TR / EN / DE, modele özel sabitlenmiş hazır sesler, Türkçe metin normalleştirme, sessizlik koruması (otomatik yeniden deneme) ve `[bekle: 1.5s]` gerçek sessizlik duraklamaları.
- **Arayüzden Ortam Ayarları:** `HF_TOKEN` (maskeli), `HF_HUB_CACHE` ve Windows symlink uyarısı ayarlarını doğrudan **Sistem** sayfasından kaydedin (`settings.json` Git'e girmez).
- **Depolama & Kılavuz:** Tam yerel `outputs/` yolu, canlı `MB`/`GB` kullanımı, tekil/toplu silme, 3 dilli (`TR`/`EN`/`DE`) kılavuz ve **Teknik & Modeller** inceleyici sayfası.
- **Otomatik Donanım Algılama:** `CUDA` / `MPS` / `CPU`. `≤ 6 GB` VRAM'de otomatik `float16` ve `low_vram`.

## Klasör Yapısı

```text
voice-studio/
├── backend/              # FastAPI sunucusu, TTS motoru, ses işleme ve model yönetimi
├── frontend/             # HTML/CSS/JS arayüz ve i18n (tr, en, de)
├── models/
│   ├── base/             # Salt okunur temel model alanı (Git dışı)
│   └── profiles/         # İzole kullanıcı profilleri (Git dışı)
├── outputs/              # Üretilen WAV/MP3 dosyaları (Git dışı)
├── voices/               # Eski profil uyumluluk klasörü (Git dışı)
├── temp/                 # Geçici yükleme alanı (Git dışı)
├── tests/                # Birim, API ve statik kalite testleri
├── Baslat.bat            # Windows başlatıcı
├── baslat.sh             # Linux / macOS başlatıcı
├── run.py                # Otomatik port ve tarayıcı açıcı
├── requirements.txt      # Python bağımlılıkları
├── LICENSE               # Özel Kaynak Görünür Lisans (Custom Source-Available)
└── README.md
```

## Hızlı Başlangıç

- **Gerekli Python Sürümü:** **Python 3.10 veya 3.11** (önerilen: `Python 3.11`; `3.12+` bazı ek TTS paketlerinde derleme hatası çıkarabilir).
- **Windows:** `Baslat.bat` dosyasını çift tıklayın.
- **Linux / macOS:**

```bash
chmod +x baslat.sh
./baslat.sh
```

> **Not:** İlk model indirmeden önce isterseniz **Sistem → Hugging Face & Ortam Ayarları** bölümünden `HF_TOKEN` ve özel önbellek klasörünüzü (`HF_HUB_CACHE`, ör. `D:\hf_cache`) kaydedebilirsiniz. Bu ayarlar `.gitignore` içindeki `settings.json` dosyasında tutulur.

## Modeller

| Seviye | Model | Repo | Tahmini Boyut | Klonlama VRAM | Üretim VRAM | Min. Kayıt |
|---|---|---|---|---|---|---|
| Zayıf | OpenVoice V2 Lite | `myshell-ai/OpenVoiceV2` | 0.13 GB | ~1–2 GB | ~1–2 GB | 3 sn |
| Orta 1 | XTTS-v2 Multilingual | `tts-hub/XTTS-v2` | 2.09 GB | ~2–4 GB | ~3–4 GB | 6 sn |
| Orta 2 | OmniVoice | `k2-fsa/OmniVoice` | 3.27 GB | ~3–4 GB | ~3–5 GB | 3 sn |
| İleri | Chatterbox Studio | `ResembleAI/chatterbox` | 13.87 GB | ~6–8 GB | ~8–12 GB | 6 sn |

## Testler

```bash
python tests/check_static.py
python tests/test_units.py
python tests/test_api.py
```

## Lisans

**Özel Kaynak Görünür Lisans (Custom Source-Available)** — Kullanım serbest, değiştirme / fork / yeniden dağıtım telif sahibinin yazılı iznine veya e-posta onayına tabidir. Detaylar için bkz. [LICENSE](LICENSE).
