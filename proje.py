# -*- coding: utf-8 -*-
"""
"Kendi Haritanda Teslimat Ajanı" Dönem Projesi
Öğrenci : Ayşe Selin Aydın
Öğrenci No: 2322120079
Bölge   : İstanbul / Beşiktaş – Bebek Mahallesi

Bu dosya yalnızca sade Python fonksiyonları kullanır (class yapısı yoktur).
Standart kütüphaneler (csv, math, heapq, random, itertools) ve grafik için
matplotlib kullanılmıştır.
"""

import csv
import heapq
import itertools
import math
import random
import matplotlib.pyplot as plt

# =============================================================================
# SABİT PARAMETRELER
# =============================================================================
POPULASYON = 50
NESIL = 200
PC = 0.9
PM = 0.1
SEED_BASLANGIC = 2322120079
DUNYA_YARICAPI_KM = 6371.0
CALISTIRMA_SAYISI = 10


# =============================================================================
# VERİ OKUMA FONKSİYONLARI
# =============================================================================
def noktalar_oku(dosya_yolu):
    """noktalar.csv dosyasını okur ve {ad: (enlem, boylam)} sözlüğü döndürür."""
    noktalar = {}
    with open(dosya_yolu, mode="r", encoding="utf-8-sig", newline="") as dosya:
        okuyucu = csv.DictReader(dosya)
        for satir in okuyucu:
            ad = satir["ad"].strip()
            enlem = float(satir["enlem"].strip())
            boylam = float(satir["boylam"].strip())
            noktalar[ad] = (enlem, boylam)
    return noktalar


def yollar_oku(dosya_yolu):
    """yollar.csv dosyasını okur ve çift yönlü komşuluk listesi sözlüğü döndürür."""
    graf = {}
    with open(dosya_yolu, mode="r", encoding="utf-8-sig", newline="") as dosya:
        okuyucu = csv.DictReader(dosya)
        for satir in okuyucu:
            a = satir["a"].strip()
            b = satir["b"].strip()
            km = float(satir["km"].strip())
            if a not in graf:
                graf[a] = []
            if b not in graf:
                graf[b] = []
            # Yollar çift yönlü olarak eklenir
            graf[a].append((b, km))
            graf[b].append((a, km))
    return graf


# =============================================================================
# SEZGİSEL FONKSİYON (HAVERSINE) VE A* ALGORİTMASI
# =============================================================================
def haversine(nokta1, nokta2):
    """
    İki (enlem, boylam) koordinatı arasındaki kuş uçuşu mesafeyi (km)
    Haversine formülü ile hesaplar (R = 6371.0 km).
    """
    enlem1, boylam1 = nokta1
    enlem2, boylam2 = nokta2

    phi1 = math.radians(enlem1)
    phi2 = math.radians(enlem2)
    d_phi = math.radians(enlem2 - enlem1)
    d_lambda = math.radians(boylam2 - boylam1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return DUNYA_YARICAPI_KM * c


def a_yildiz(graf, baslangic, hedef, h_fonk=None):
    """
    A* (A-Star) en kısa yol algoritması.
    - f(n) = g(n) + h(n)
    - heapq öncelik kuyruğu kullanılır.
    - Hedef testi düğüm kuyruktan çıkarılırken (pop) yapılır.
    - f eşitliğinde düğüm adına göre alfabetik sıra uygulanır.

    Döndürür: (yol_listesi, toplam_mesafe_km, acilan_dugumler_listesi)
    """
    if h_fonk is None:
        h_fonk = lambda dugum: 0.0

    # Öncelik kuyruğu elemanları: (f_degeri, dugum_adi, g_degeri)
    # Python tuple karşılaştırmasında f eşitse 2. eleman olan dugum_adi alfabetik sıralanır.
    kuyruk = [(h_fonk(baslangic), baslangic, 0.0)]
    en_iyi_g = {baslangic: 0.0}
    ebeveyn = {baslangic: None}
    kapali = set()
    acilan_dugumler = []

    while kuyruk:
        f_degeri, mevcut, g_degeri = heapq.heappop(kuyruk)

        # Daha önce en iyi maliyetle açılmış bir düğümse atla
        if mevcut in kapali:
            continue

        # Düğümü aç (kapatılanlar kümesine ve açılan sırasına ekle)
        kapali.add(mevcut)
        acilan_dugumler.append(mevcut)

        # Hedef testi düğüm kuyruktan çıkarılırken (pop) yapılır
        if mevcut == hedef:
            yol = []
            aktif = mevcut
            while aktif is not None:
                yol.append(aktif)
                aktif = ebeveyn[aktif]
            yol.reverse()
            return yol, g_degeri, acilan_dugumler

        # Komşuları incele
        for komsu, maliyet in graf.get(mevcut, []):
            if komsu in kapali:
                continue
            yeni_g = g_degeri + maliyet
            if komsu not in en_iyi_g or yeni_g < en_iyi_g[komsu]:
                en_iyi_g[komsu] = yeni_g
                ebeveyn[komsu] = mevcut
                yeni_f = yeni_g + h_fonk(komsu)
                heapq.heappush(kuyruk, (yeni_f, komsu, yeni_g))

    # Hedefe ulaşılamadıysa
    return [], float("inf"), acilan_dugumler


def mesafe_matrisi_olustur(graf, dugumler, h_olusturucu=None):
    """
    Verilen düğümler arasındaki tüm çiftlerin gerçek yol mesafelerini
    a_yildiz fonksiyonuyla hesaplar ve simetrik mesafe/yol matrislerini döndürür.

    h_olusturucu: hedef düğümü alıp h_fonk(dugum) döndüren fonksiyon (None ise h=0).
    Döndürür: (mesafe_matrisi, yol_matrisi)
    """
    mesafe_matrisi = {u: {v: 0.0 for v in dugumler} for u in dugumler}
    yol_matrisi = {u: {v: [u] for v in dugumler} for u in dugumler}

    # Simetrik olduğu için yalnızca i < j çiftleri hesaplanır (9 nokta için 36 çift)
    n = len(dugumler)
    for i in range(n):
        for j in range(i + 1, n):
            u = dugumler[i]
            v = dugumler[j]
            h_fonk = h_olusturucu(v) if h_olusturucu is not None else None
            yol, mesafe, _ = a_yildiz(graf, u, v, h_fonk)
            mesafe_matrisi[u][v] = mesafe
            mesafe_matrisi[v][u] = mesafe
            yol_matrisi[u][v] = yol
            yol_matrisi[v][u] = list(reversed(yol))

    return mesafe_matrisi, yol_matrisi


# =============================================================================
# GENETİK ALGORİTMA FONKSİYONLARI
# =============================================================================
def tur_uzunlugu_hesapla(depo, sira, mesafe_matrisi):
    """Depo -> adresler -> Depo kapalı turunun toplam uzunluğunu (km) hesaplar."""
    toplam = mesafe_matrisi[depo][sira[0]]
    for i in range(len(sira) - 1):
        toplam += mesafe_matrisi[sira[i]][sira[i + 1]]
    toplam += mesafe_matrisi[sira[-1]][depo]
    return toplam


def rulet_secimi(populasyon, uygunluklar, rng):
    """Uygunluk değerleriyle orantılı olarak rulet tekerleği seçimi yapar."""
    toplam_uygunluk = sum(uygunluklar)
    hedef = rng.random() * toplam_uygunluk
    birikimli = 0.0
    for birey, uygunluk in zip(populasyon, uygunluklar):
        birikimli += uygunluk
        if birikimli >= hedef:
            return birey[:]
    return populasyon[-1][:]


def order_crossover(ebeveyn1, ebeveyn2, rng):
    """
    Permütasyon kodlama için Order Crossover (OX) çaprazlama operatörü.
    İki ebeveynden iki geçerli çocuk permütasyonu üretir.
    """
    n = len(ebeveyn1)
    if n < 2:
        return ebeveyn1[:], ebeveyn2[:]

    kesim1, kesim2 = sorted(rng.sample(range(n), 2))

    def tek_cocuk_uret(p1, p2):
        cocuk = [None] * n
        # kesim1..kesim2 arasını ilk ebeveynden koru
        cocuk[kesim1 : kesim2 + 1] = p1[kesim1 : kesim2 + 1]
        mevcut_elemanlar = set(cocuk[kesim1 : kesim2 + 1])

        # Kalan genleri ikinci ebeveyndeki sırayla (kesim2 + 1'den başlayarak) yerleştir
        p2_sirali = p2[kesim2 + 1 :] + p2[: kesim2 + 1]
        eklenecekler = [gen for gen in p2_sirali if gen not in mevcut_elemanlar]

        konum = (kesim2 + 1) % n
        for gen in eklenecekler:
            cocuk[konum] = gen
            konum = (konum + 1) % n
        return cocuk

    return tek_cocuk_uret(ebeveyn1, ebeveyn2), tek_cocuk_uret(ebeveyn2, ebeveyn1)


def swap_mutasyon(birey, pm, rng):
    """Verilen pm olasılığıyla bireydeki rastgele iki genin yerini değiştirir."""
    if len(birey) >= 2 and rng.random() < pm:
        i, j = rng.sample(range(len(birey)), 2)
        birey[i], birey[j] = birey[j], birey[i]
    return birey


def genetik_algoritma(
    depo,
    adresler,
    mesafe_matrisi,
    populasyon_boyutu=POPULASYON,
    nesil_sayisi=NESIL,
    pc=PC,
    pm=PM,
    seed=SEED_BASLANGIC,
):
    """
    Teslimat rotası optimizasyonu için Genetik Algoritma.
    - Permütasyon kodlama (adresler)
    - Uygunluk: f = 1 / tur_uzunlugu
    - Rulet seçimi
    - Order Crossover (OX, olasılık pc)
    - Swap mutasyonu (olasılık pm)
    - Elitizm: en iyi 1 birey doğrudan sonraki nesle aktarılır.

    Döndürür: (en_iyi_tam_tur, en_iyi_mesafe, en_iyi_gecmis, ortalama_gecmis)
    """
    rng = random.Random(seed)

    # Başlangıç popülasyonunu rastgele permütasyonlarla oluştur
    populasyon = [rng.sample(adresler, len(adresler)) for _ in range(populasyon_boyutu)]

    en_iyi_gecmis = []
    ortalama_gecmis = []
    genel_en_iyi_sira = None
    genel_en_iyi_mesafe = float("inf")

    for _ in range(nesil_sayisi):
        mesafeler = [
            tur_uzunlugu_hesapla(depo, birey, mesafe_matrisi) for birey in populasyon
        ]
        uygunluklar = [1.0 / m for m in mesafeler]

        # Nesil istatistiklerini kaydet
        en_iyi_indeks = min(range(populasyon_boyutu), key=lambda idx: mesafeler[idx])
        nesil_en_iyi_mesafe = mesafeler[en_iyi_indeks]
        nesil_ortalama_mesafe = sum(mesafeler) / populasyon_boyutu

        en_iyi_gecmis.append(nesil_en_iyi_mesafe)
        ortalama_gecmis.append(nesil_ortalama_mesafe)

        if nesil_en_iyi_mesafe < genel_en_iyi_mesafe:
            genel_en_iyi_mesafe = nesil_en_iyi_mesafe
            genel_en_iyi_sira = populasyon[en_iyi_indeks][:]

        # Elitizm: en iyi 1 bireyi koru
        yeni_populasyon = [populasyon[en_iyi_indeks][:]]

        # Kalan bireyleri rulet seçimi, OX ve swap mutasyonu ile üret
        while len(yeni_populasyon) < populasyon_boyutu:
            e1 = rulet_secimi(populasyon, uygunluklar, rng)
            e2 = rulet_secimi(populasyon, uygunluklar, rng)

            if rng.random() < pc:
                c1, c2 = order_crossover(e1, e2, rng)
            else:
                c1, c2 = e1[:], e2[:]

            c1 = swap_mutasyon(c1, pm, rng)
            yeni_populasyon.append(c1)

            if len(yeni_populasyon) < populasyon_boyutu:
                c2 = swap_mutasyon(c2, pm, rng)
                yeni_populasyon.append(c2)

        populasyon = yeni_populasyon

    en_iyi_tam_tur = [depo] + genel_en_iyi_sira + [depo]
    return en_iyi_tam_tur, genel_en_iyi_mesafe, en_iyi_gecmis, ortalama_gecmis


# =============================================================================
# KABA KUVVET (GLOBAL OPTİMUM) FONKSİYONU
# =============================================================================
def kaba_kuvvet_en_iyi_tur(depo, adresler, mesafe_matrisi):
    """
    itertools.permutations ile tüm 8! = 40.320 permütasyonu tarayarak
    gerçek global optimum tur uzunluğunu ve optimal turları bulur.
    """
    en_iyi_mesafe = float("inf")
    en_iyi_turlar = []
    toplam_deneme = 0

    for sira in itertools.permutations(adresler):
        toplam_deneme += 1
        mesafe = tur_uzunlugu_hesapla(depo, sira, mesafe_matrisi)
        if mesafe < en_iyi_mesafe - 1e-9:
            en_iyi_mesafe = mesafe
            en_iyi_turlar = [[depo] + list(sira) + [depo]]
        elif abs(mesafe - en_iyi_mesafe) <= 1e-9:
            en_iyi_turlar.append([depo] + list(sira) + [depo])

    return en_iyi_mesafe, en_iyi_turlar, toplam_deneme


# =============================================================================
# GRAFİK OLUŞTURMA FONKSİYONLARI
# =============================================================================
def nesil_grafigi_ciz(en_iyi_gecmis, ortalama_gecmis, dosya_adi="nesil_grafigi.png"):
    """İlk çalıştırma için nesillere göre en iyi ve ortalama tur uzunluğunu çizer."""
    nesiller = list(range(1, len(en_iyi_gecmis) + 1))

    plt.figure(figsize=(10, 6))
    plt.plot(nesiller, en_iyi_gecmis, color="#d62728", linewidth=2.2, label="En İyi Tur Uzunluğu")
    plt.plot(nesiller, ortalama_gecmis, color="#1f77b4", linewidth=1.8, linestyle="--", label="Ortalama Tur Uzunluğu")

    plt.title(
        f"Genetik Algoritma Yakınsama Grafiği (Seed={SEED_BASLANGIC}, pm={PM})",
        fontsize=13,
        fontweight="bold",
    )
    plt.xlabel("Nesil", fontsize=11)
    plt.ylabel("Tur Uzunluğu (km)", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(dosya_adi, dpi=150)
    plt.close()


def harita_rota_ciz(
    noktalar, graf, en_iyi_tam_tur, yol_matrisi, en_iyi_mesafe, dosya_adi="harita_rota.png"
):
    """
    Tüm 12 noktayı, gri mevcut yolları ve GA'nın bulduğu en iyi teslimat turunu
    (duraklar arası gerçek A* yolları kırmızı çizgiyle, ziyaret sıra numaralarıyla)
    harita_rota.png olarak kaydeder.
    """
    plt.figure(figsize=(11, 8))

    # 1. Mevcut tüm yolları gri çizgiyle çiz
    cizilen_kenarlar = set()
    for u, komsular in graf.items():
        for v, km in komsular:
            kenar = tuple(sorted((u, v)))
            if kenar in cizilen_kenarlar:
                continue
            cizilen_kenarlar.add(kenar)
            lat1, lon1 = noktalar[u]
            lat2, lon2 = noktalar[v]
            plt.plot(
                [lon1, lon2],
                [lat1, lat2],
                color="#b0b0b0",
                linewidth=1.6,
                zorder=1,
                label="Mevcut Yollar" if len(cizilen_kenarlar) == 1 else "",
            )

    # 2. En iyi teslimat turundaki duraklar arası gerçek A* yollarını kırmızı çizgiyle çiz
    kirmizi_etiket_eklendi = False
    for i in range(len(en_iyi_tam_tur) - 1):
        bas = en_iyi_tam_tur[i]
        son = en_iyi_tam_tur[i + 1]
        a_yildiz_yolu = yol_matrisi[bas][son]
        for j in range(len(a_yildiz_yolu) - 1):
            u = a_yildiz_yolu[j]
            v = a_yildiz_yolu[j + 1]
            lat1, lon1 = noktalar[u]
            lat2, lon2 = noktalar[v]
            plt.plot(
                [lon1, lon2],
                [lat1, lat2],
                color="#d62728",
                linewidth=2.8,
                alpha=0.85,
                zorder=2,
                label="En İyi GA Teslimat Rotası (A* Yolları)" if not kirmizi_etiket_eklendi else "",
            )
            kirmizi_etiket_eklendi = True

    # Ziyaret sıra numaraları sözlüğü (A1..A8 için 1..8)
    ziyaret_sirasi = {}
    for sira_no, durak in enumerate(en_iyi_tam_tur[1:-1], start=1):
        ziyaret_sirasi[durak] = sira_no

    # 3. Tüm 12 noktayı türlerine göre çiz
    depo_etiket = False
    adres_etiket = False
    kavsak_etiket = False

    # Etiket çakışmalarını azaltmak için nokta bazlı küçük (dx, dy) ofsetleri
    etiket_ofset = {
        "D": (8, -14),
        "A1": (-48, 8),
        "A2": (8, 6),
        "A3": (8, -12),
        "A4": (8, 6),
        "A5": (-46, -14),
        "A6": (-46, 6),
        "A7": (8, 8),
        "A8": (8, 8),
        "K1": (8, 6),
        "K2": (8, -14),
        "K3": (8, 4),
    }

    for ad, (enlem, boylam) in noktalar.items():
        if ad == "D":
            plt.scatter(
                boylam,
                enlem,
                c="#2ca02c",
                s=190,
                marker="s",
                edgecolors="black",
                linewidths=1.2,
                zorder=4,
                label="Depo (D)" if not depo_etiket else "",
            )
            depo_etiket = True
            metin = "D (Depo)"
        elif ad.startswith("A"):
            plt.scatter(
                boylam,
                enlem,
                c="#1f77b4",
                s=130,
                marker="o",
                edgecolors="black",
                linewidths=1.0,
                zorder=4,
                label="Teslimat Adresleri (A1-A8)" if not adres_etiket else "",
            )
            adres_etiket = True
            metin = f"{ad} (#{ziyaret_sirasi[ad]})"
        else:
            plt.scatter(
                boylam,
                enlem,
                c="#ff7f0e",
                s=95,
                marker="^",
                edgecolors="black",
                linewidths=0.9,
                zorder=3,
                label="Kavşaklar (K1-K3)" if not kavsak_etiket else "",
            )
            kavsak_etiket = True
            metin = ad

        dx, dy = etiket_ofset.get(ad, (6, 6))
        plt.annotate(
            metin,
            (boylam, enlem),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=9,
            fontweight="bold" if not ad.startswith("K") else "normal",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75),
            zorder=5,
        )

    tur_metni = " -> ".join(en_iyi_tam_tur)
    plt.title(
        f"Bebek Mahallesi En İyi Teslimat Rotası ({en_iyi_mesafe:.2f} km)\n{tur_metni}",
        fontsize=12,
        fontweight="bold",
    )
    plt.xlabel("Boylam (°)", fontsize=11)
    plt.ylabel("Enlem (°)", fontsize=11)
    plt.margins(x=0.12, y=0.08)
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.legend(loc="upper left", fontsize=9, framealpha=0.9)
    plt.tight_layout()
    plt.savefig(dosya_adi, dpi=150)
    plt.close()


# =============================================================================
# ANA PROJE AKIŞI
# =============================================================================
def ana_program():
    print("=" * 82)
    print("KENDİ HARİTANDA TESLİMAT AJANI - İSTANBUL / BEŞİKTAŞ – BEBEK MAHALLESİ")
    print("Öğrenci: Ayşe Selin Aydın | Öğrenci No: 2322120079")
    print("=" * 82)

    # 1. Verileri oku
    noktalar = noktalar_oku("noktalar.csv")
    graf = yollar_oku("yollar.csv")
    depo = "D"
    adresler = [f"A{i}" for i in range(1, 9)]
    hedef_dugumler = [depo] + adresler  # 9 nokta (D ve A1..A8)

    # 2. A* (gerçek h: Haversine) vs A* (h = 0: bilgisiz arama) karşılaştırması
    print("\n1) A* KARŞILAŞTIRMA TABLOSU: D -> A1..A8 (Gerçek Haversine h vs h = 0)")
    print("-" * 102)
    print(
        f"{'Hedef':<6} | {'Mesafe (km)':>11} | {'Açılan (h)':>10} | {'Açılan (h=0)':>12} | "
        f"{'Fark':>5} | {'Bulunan Yol'}"
    )
    print("-" * 102)

    toplam_acilan_h = 0
    toplam_acilan_h0 = 0
    for hedef in adresler:
        h_fonk = lambda dugum, h_hedef=hedef: haversine(noktalar[dugum], noktalar[h_hedef])
        yol_h, km_h, acilan_h = a_yildiz(graf, depo, hedef, h_fonk)
        yol_h0, km_h0, acilan_h0 = a_yildiz(graf, depo, hedef, None)

        toplam_acilan_h += len(acilan_h)
        toplam_acilan_h0 += len(acilan_h0)

        fark = len(acilan_h0) - len(acilan_h)
        yol_str = " -> ".join(yol_h)
        print(
            f"{hedef:<6} | {km_h:>11.2f} | {len(acilan_h):>10d} | {len(acilan_h0):>12d} | "
            f"{fark:>+5d} | {yol_str}"
        )
        # Her iki aramanın aynı en kısa mesafeyi bulduğunu doğrula
        assert abs(km_h - km_h0) < 1e-9, f"{hedef} için h ve h=0 mesafeleri uyuşmuyor!"

    print("-" * 102)
    print(
        f"TOPLAM AÇILAN DÜĞÜM -> Gerçek h: {toplam_acilan_h} | h = 0: {toplam_acilan_h0} "
        f"(Tasarruf: {toplam_acilan_h0 - toplam_acilan_h} düğüm)"
    )

    # 3. 9 nokta (36 çift) için simetrik mesafe matrisi
    h_olusturucu = lambda hedef: (lambda dugum: haversine(noktalar[dugum], noktalar[hedef]))
    mesafe_matrisi, yol_matrisi = mesafe_matrisi_olustur(graf, hedef_dugumler, h_olusturucu)

    print("\n2) SİMETRİK MESAFE MATRİSİ (9 NOKTA, 36 ÇİFT - km)")
    baslik = "      " + "".join(f"{d:>7}" for d in hedef_dugumler)
    print(baslik)
    print("-" * len(baslik))
    for u in hedef_dugumler:
        satir = f"{u:<6}" + "".join(f"{mesafe_matrisi[u][v]:>7.2f}" for v in hedef_dugumler)
        print(satir)

    # 4. Kaba kuvvet ile gerçek global optimum (8! = 40.320)
    opt_mesafe, opt_turlar, taranan_sayi = kaba_kuvvet_en_iyi_tur(depo, adresler, mesafe_matrisi)
    print("\n3) KABA KUVVET (BRUTE-FORCE) GERÇEK GLOBAL OPTİMUM")
    print(f"Taranan permütasyon sayısı : {taranan_sayi:,} (8!)")
    print(f"Gerçek global optimum tur  : {opt_mesafe:.2f} km")
    for idx, tur in enumerate(opt_turlar, start=1):
        print(f"  Optimal Tur {idx}: {' -> '.join(tur)}")

    # 5. Genetik Algoritma deneyleri (10 seed, pm = 0.1 ve pm = 0.0)
    print("\n4) GENETİK ALGORİTMA DENEYLERİ (10 SEED: 2322120079 .. 2322120088)")
    print(f"Parametreler: POPULASYON={POPULASYON}, NESIL={NESIL}, PC={PC}, ELİTİZM=1")

    ilk_calistirma_en_iyi_gecmis = None
    ilk_calistirma_ort_gecmis = None
    en_iyi_genel_tur = None
    en_iyi_genel_mesafe = float("inf")

    for pm_degeri in (PM, 0.0):
        print(f"\n--- Deney: pm = {pm_degeri} ---")
        sonuclar = []
        opt_sayisi = 0

        for i in range(CALISTIRMA_SAYISI):
            seed = SEED_BASLANGIC + i
            tur, mesafe, en_iyi_gecmis, ort_gecmis = genetik_algoritma(
                depo=depo,
                adresler=adresler,
                mesafe_matrisi=mesafe_matrisi,
                populasyon_boyutu=POPULASYON,
                nesil_sayisi=NESIL,
                pc=PC,
                pm=pm_degeri,
                seed=seed,
            )
            opt_mu = abs(mesafe - opt_mesafe) <= 1e-6
            if opt_mu:
                opt_sayisi += 1
            sonuclar.append((seed, mesafe, tur, opt_mu))

            # İlk çalıştırma (i = 0, seed = 2322120079, pm = 0.1) verilerini grafik için sakla
            if pm_degeri == PM and i == 0:
                ilk_calistirma_en_iyi_gecmis = en_iyi_gecmis
                ilk_calistirma_ort_gecmis = ort_gecmis

            if pm_degeri == PM and mesafe < en_iyi_genel_mesafe:
                en_iyi_genel_mesafe = mesafe
                en_iyi_genel_tur = tur

            durum = "OPTİMUM" if opt_mu else f"+{mesafe - opt_mesafe:.2f} km"
            print(f"  Çalıştırma {i + 1:2d} (seed={seed}): {mesafe:6.2f} km [{durum}] | {' -> '.join(tur)}")

        mesafe_listesi = [s[1] for s in sonuclar]
        en_iyi = min(mesafe_listesi)
        ortalama = sum(mesafe_listesi) / len(mesafe_listesi)
        en_kotu = max(mesafe_listesi)
        oran = (opt_sayisi / CALISTIRMA_SAYISI) * 100.0

        print(f"Özet (pm = {pm_degeri}):")
        print(f"  En iyi tur          : {en_iyi:.2f} km")
        print(f"  Ortalama tur        : {ortalama:.2f} km")
        print(f"  En kötü tur         : {en_kotu:.2f} km")
        print(f"  Optimuma ulaşma     : {opt_sayisi}/{CALISTIRMA_SAYISI} (%{oran:.1f})")

    # 6. Grafikleri kaydet
    nesil_grafigi_ciz(ilk_calistirma_en_iyi_gecmis, ilk_calistirma_ort_gecmis, "nesil_grafigi.png")
    harita_rota_ciz(
        noktalar, graf, en_iyi_genel_tur, yol_matrisi, en_iyi_genel_mesafe, "harita_rota.png"
    )
    print("\n5) GRAFİKLER KAYDEDİLDİ")
    print("  - nesil_grafigi.png (i=0, seed=2322120079, pm=0.1)")
    print("  - harita_rota.png   (Bebek Mahallesi en iyi teslimat rotası)")


if __name__ == "__main__":
    ana_program()
