# -*- coding: utf-8 -*-
"""
Örnekşehir Doğrulama Testleri
Öğrenci   : Ayşe Selin Aydın
Öğrenci No: 2322120079

proje.py içindeki a_yildiz, mesafe_matrisi_olustur ve genetik_algoritma
fonksiyonlarını doğrudan import ederek Örnekşehir grafı üzerinde test eder.
"""

from proje import (
    NESIL,
    PC,
    PM,
    POPULASYON,
    SEED_BASLANGIC,
    a_yildiz,
    genetik_algoritma,
    mesafe_matrisi_olustur,
)

# =============================================================================
# ÖRNEKŞEHİR GRAF TANIMI (11 ÇİFT YÖNLÜ YOL) VE G İÇİN SEZGİSEL DEĞERLER (h)
# =============================================================================
ORNEKSEHIR_YOLLAR = [
    ("S", "A", 3),
    ("S", "B", 4),
    ("A", "C", 3),
    ("B", "D", 4),
    ("C", "E", 5),
    ("D", "F", 5),
    ("F", "G", 4),
    ("E", "G", 7),
    ("A", "B", 6),
    ("C", "D", 5),
    ("D", "E", 6),
]

# Hedef G için kabul edilebilir (admissible) sezgisel h değerleri
ORNEKSEHIR_H_G = {
    "S": 16,
    "A": 15,
    "B": 12,
    "C": 12,
    "D": 8,
    "E": 7,
    "F": 4,
    "G": 0,
}


def orneksehir_graf_olustur(yollar):
    """Verilen (a, b, km) listesinden çift yönlü komşuluk listesi oluşturur."""
    graf = {}
    for a, b, km in yollar:
        if a not in graf:
            graf[a] = []
        if b not in graf:
            graf[b] = []
        graf[a].append((b, float(km)))
        graf[b].append((a, float(km)))
    return graf


def testleri_calistir():
    print("=" * 72)
    print("ÖRNEKŞEHİR DOĞRULAMA TESTLERİ (proje.py fonksiyonları ile)")
    print("=" * 72)

    graf = orneksehir_graf_olustur(ORNEKSEHIR_YOLLAR)
    tum_gecti = True

    # -------------------------------------------------------------------------
    # TEST 1: A* (gerçek h): S-B-D-F-G, 17 km, açılan düğümler S B D F G (5)
    # -------------------------------------------------------------------------
    yol1, mesafe1, acilan1 = a_yildiz(
        graf, "S", "G", h_fonk=lambda dugum: ORNEKSEHIR_H_G[dugum]
    )
    beklenen_yol1 = ["S", "B", "D", "F", "G"]
    beklenen_acilan1 = ["S", "B", "D", "F", "G"]
    test1_ok = (
        yol1 == beklenen_yol1
        and abs(mesafe1 - 17.0) < 1e-9
        and acilan1 == beklenen_acilan1
        and len(acilan1) == 5
    )
    tum_gecti = tum_gecti and test1_ok

    print(f"\n[Test 1] A* (gerçek h) -> {'GEÇTİ' if test1_ok else 'KALDI'}")
    print(f"  Bulunan yol    : {'-'.join(yol1)} ({mesafe1:.0f} km)")
    print(f"  Açılan düğümler: {' '.join(acilan1)} ({len(acilan1)} düğüm)")

    # -------------------------------------------------------------------------
    # TEST 2: A* (h = 0): S-B-D-F-G, 17 km, açılan düğümler S A B C D E F G (8)
    # -------------------------------------------------------------------------
    yol2, mesafe2, acilan2 = a_yildiz(graf, "S", "G", h_fonk=None)
    beklenen_yol2 = ["S", "B", "D", "F", "G"]
    beklenen_acilan2 = ["S", "A", "B", "C", "D", "E", "F", "G"]
    test2_ok = (
        yol2 == beklenen_yol2
        and abs(mesafe2 - 17.0) < 1e-9
        and acilan2 == beklenen_acilan2
        and len(acilan2) == 8
    )
    tum_gecti = tum_gecti and test2_ok

    print(f"\n[Test 2] A* (h = 0)    -> {'GEÇTİ' if test2_ok else 'KALDI'}")
    print(f"  Bulunan yol    : {'-'.join(yol2)} ({mesafe2:.0f} km)")
    print(f"  Açılan düğümler: {' '.join(acilan2)} ({len(acilan2)} düğüm)")

    # -------------------------------------------------------------------------
    # TEST 3: GA (depo S; adresler A, B, F, G; h = 0): 35 km
    #         (S-A-G-F-B-S veya S-B-F-G-A-S)
    # -------------------------------------------------------------------------
    depo = "S"
    adresler = ["A", "B", "F", "G"]
    mesafe_matrisi, _ = mesafe_matrisi_olustur(graf, [depo] + adresler, h_olusturucu=None)

    en_iyi_tur, en_iyi_mesafe, _, _ = genetik_algoritma(
        depo=depo,
        adresler=adresler,
        mesafe_matrisi=mesafe_matrisi,
        populasyon_boyutu=POPULASYON,
        nesil_sayisi=NESIL,
        pc=PC,
        pm=PM,
        seed=SEED_BASLANGIC,
    )
    beklenen_turlar = [
        ["S", "A", "G", "F", "B", "S"],
        ["S", "B", "F", "G", "A", "S"],
    ]
    test3_ok = abs(en_iyi_mesafe - 35.0) < 1e-9 and en_iyi_tur in beklenen_turlar
    tum_gecti = tum_gecti and test3_ok

    print(f"\n[Test 3] GA (h = 0)    -> {'GEÇTİ' if test3_ok else 'KALDI'}")
    print(f"  Bulunan tur    : {'-'.join(en_iyi_tur)} ({en_iyi_mesafe:.0f} km)")

    print("\n" + "=" * 72)
    print(f"GENEL SONUÇ: {'TÜM TESTLER GEÇTİ (3/3)' if tum_gecti else 'BAZI TESTLER KALDI'}")
    print("=" * 72)

    if not tum_gecti:
        raise SystemExit(1)


if __name__ == "__main__":
    testleri_calistir()
