# Extracted from beicicc__ptcg-public-experiment-snapshot-jul20.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 3]
import pandas as pd
import matplotlib.pyplot as plt

records = [
  {
    "experiment": 2,
    "date": "2026-06-17",
    "profile": "Other",
    "public_score": 556.4,
    "status": "complete"
  },
  {
    "experiment": 3,
    "date": "2026-06-17",
    "profile": "Great Tusk / Crustle",
    "public_score": 741.4,
    "status": "complete"
  },
  {
    "experiment": 4,
    "date": "2026-06-17",
    "profile": "Great Tusk / Crustle",
    "public_score": 766.6,
    "status": "complete"
  },
  {
    "experiment": 5,
    "date": "2026-06-17",
    "profile": "Lucario",
    "public_score": 410.9,
    "status": "complete"
  },
  {
    "experiment": 6,
    "date": "2026-06-17",
    "profile": "Lucario",
    "public_score": 870.3,
    "status": "complete"
  },
  {
    "experiment": 7,
    "date": "2026-06-18",
    "profile": "Lucario",
    "public_score": 757.1,
    "status": "complete"
  },
  {
    "experiment": 8,
    "date": "2026-06-18",
    "profile": "Other",
    "public_score": 799.5,
    "status": "complete"
  },
  {
    "experiment": 9,
    "date": "2026-06-18",
    "profile": "Lucario",
    "public_score": 893.0,
    "status": "complete"
  },
  {
    "experiment": 10,
    "date": "2026-06-18",
    "profile": "Great Tusk / Crustle",
    "public_score": 885.6,
    "status": "complete"
  },
  {
    "experiment": 11,
    "date": "2026-06-18",
    "profile": "Other",
    "public_score": 885.8,
    "status": "complete"
  },
  {
    "experiment": 12,
    "date": "2026-06-19",
    "profile": "Other",
    "public_score": 748.4,
    "status": "complete"
  },
  {
    "experiment": 13,
    "date": "2026-06-19",
    "profile": "Lucario",
    "public_score": 858.4,
    "status": "complete"
  },
  {
    "experiment": 14,
    "date": "2026-06-19",
    "profile": "Lucario",
    "public_score": 681.2,
    "status": "complete"
  },
  {
    "experiment": 15,
    "date": "2026-06-19",
    "profile": "Other",
    "public_score": 694.3,
    "status": "complete"
  },
  {
    "experiment": 16,
    "date": "2026-06-19",
    "profile": "Lucario",
    "public_score": 746.6,
    "status": "complete"
  },
  {
    "experiment": 17,
    "date": "2026-06-20",
    "profile": "Other",
    "public_score": 673.0,
    "status": "complete"
  },
  {
    "experiment": 18,
    "date": "2026-06-20",
    "profile": "Lucario",
    "public_score": 838.3,
    "status": "complete"
  },
  {
    "experiment": 19,
    "date": "2026-06-20",
    "profile": "Other",
    "public_score": 550.1,
    "status": "complete"
  },
  {
    "experiment": 20,
    "date": "2026-06-20",
    "profile": "Great Tusk / Crustle",
    "public_score": 783.2,
    "status": "complete"
  },
  {
    "experiment": 21,
    "date": "2026-06-20",
    "profile": "Lucario",
    "public_score": 807.4,
    "status": "complete"
  },
  {
    "experiment": 22,
    "date": "2026-06-21",
    "profile": "Lucario",
    "public_score": 637.9,
    "status": "complete"
  },
  {
    "experiment": 23,
    "date": "2026-06-21",
    "profile": "Great Tusk / Crustle",
    "public_score": 828.6,
    "status": "complete"
  },
  {
    "experiment": 24,
    "date": "2026-06-21",
    "profile": "Alakazam",
    "public_score": 713.2,
    "status": "complete"
  },
  {
    "experiment": 25,
    "date": "2026-06-21",
    "profile": "Other",
    "public_score": 778.0,
    "status": "complete"
  },
  {
    "experiment": 26,
    "date": "2026-06-21",
    "profile": "Lucario",
    "public_score": 632.7,
    "status": "complete"
  },
  {
    "experiment": 27,
    "date": "2026-06-22",
    "profile": "Lucario",
    "public_score": 652.0,
    "status": "complete"
  },
  {
    "experiment": 28,
    "date": "2026-06-22",
    "profile": "Alakazam",
    "public_score": 783.9,
    "status": "complete"
  },
  {
    "experiment": 29,
    "date": "2026-06-22",
    "profile": "Lucario",
    "public_score": 768.8,
    "status": "complete"
  },
  {
    "experiment": 30,
    "date": "2026-06-22",
    "profile": "Great Tusk / Crustle",
    "public_score": 782.1,
    "status": "complete"
  },
  {
    "experiment": 31,
    "date": "2026-06-22",
    "profile": "Great Tusk / Crustle",
    "public_score": 752.8,
    "status": "complete"
  },
  {
    "experiment": 32,
    "date": "2026-06-23",
    "profile": "Alakazam",
    "public_score": 854.6,
    "status": "complete"
  },
  {
    "experiment": 33,
    "date": "2026-06-23",
    "profile": "Lucario",
    "public_score": 737.1,
    "status": "complete"
  },
  {
    "experiment": 34,
    "date": "2026-06-23",
    "profile": "Other",
    "public_score": 686.7,
    "status": "complete"
  },
  {
    "experiment": 35,
    "date": "2026-06-23",
    "profile": "Great Tusk / Crustle",
    "public_score": 709.0,
    "status": "complete"
  },
  {
    "experiment": 36,
    "date": "2026-06-23",
    "profile": "Alakazam",
    "public_score": 1027.6,
    "status": "complete"
  },
  {
    "experiment": 37,
    "date": "2026-06-24",
    "profile": "Alakazam",
    "public_score": 822.1,
    "status": "complete"
  },
  {
    "experiment": 38,
    "date": "2026-06-24",
    "profile": "Other",
    "public_score": 619.5,
    "status": "complete"
  },
  {
    "experiment": 39,
    "date": "2026-06-24",
    "profile": "Other",
    "public_score": 609.0,
    "status": "complete"
  },
  {
    "experiment": 40,
    "date": "2026-06-24",
    "profile": "Great Tusk / Crustle",
    "public_score": 787.1,
    "status": "complete"
  },
  {
    "experiment": 41,
    "date": "2026-06-24",
    "profile": "Alakazam",
    "public_score": 835.2,
    "status": "complete"
  },
  {
    "experiment": 42,
    "date": "2026-06-26",
    "profile": "Great Tusk / Crustle",
    "public_score": 617.0,
    "status": "complete"
  },
  {
    "experiment": 43,
    "date": "2026-06-26",
    "profile": "Alakazam",
    "public_score": 621.3,
    "status": "complete"
  },
  {
    "experiment": 44,
    "date": "2026-06-26",
    "profile": "Tomato Archaludon",
    "public_score": 765.8,
    "status": "complete"
  },
  {
    "experiment": 45,
    "date": "2026-06-26",
    "profile": "Other",
    "public_score": 608.3,
    "status": "complete"
  },
  {
    "experiment": 46,
    "date": "2026-06-26",
    "profile": "Alakazam",
    "public_score": 779.3,
    "status": "complete"
  },
  {
    "experiment": 47,
    "date": "2026-06-28",
    "profile": "Other",
    "public_score": 622.0,
    "status": "complete"
  },
  {
    "experiment": 48,
    "date": "2026-06-28",
    "profile": "Alakazam",
    "public_score": 591.6,
    "status": "complete"
  },
  {
    "experiment": 49,
    "date": "2026-06-28",
    "profile": "Archaludon Metal",
    "public_score": 738.0,
    "status": "complete"
  },
  {
    "experiment": 50,
    "date": "2026-06-28",
    "profile": "Great Tusk / Crustle",
    "public_score": 755.2,
    "status": "complete"
  },
  {
    "experiment": 51,
    "date": "2026-06-28",
    "profile": "Alakazam",
    "public_score": 746.1,
    "status": "complete"
  },
  {
    "experiment": 52,
    "date": "2026-06-29",
    "profile": "Archaludon Metal",
    "public_score": 813.1,
    "status": "complete"
  },
  {
    "experiment": 53,
    "date": "2026-06-29",
    "profile": "Alakazam",
    "public_score": 445.6,
    "status": "complete"
  },
  {
    "experiment": 54,
    "date": "2026-06-29",
    "profile": "Great Tusk / Crustle",
    "public_score": 689.8,
    "status": "complete"
  },
  {
    "experiment": 55,
    "date": "2026-06-29",
    "profile": "Archaludon Metal",
    "public_score": 1030.6,
    "status": "complete"
  },
  {
    "experiment": 56,
    "date": "2026-06-29",
    "profile": "Alakazam",
    "public_score": 697.8,
    "status": "complete"
  },
  {
    "experiment": 57,
    "date": "2026-06-30",
    "profile": "Archaludon Metal",
    "public_score": 677.2,
    "status": "complete"
  },
  {
    "experiment": 58,
    "date": "2026-06-30",
    "profile": "Alakazam",
    "public_score": 662.2,
    "status": "complete"
  },
  {
    "experiment": 59,
    "date": "2026-06-30",
    "profile": "Great Tusk / Crustle",
    "public_score": 573.9,
    "status": "complete"
  },
  {
    "experiment": 60,
    "date": "2026-06-30",
    "profile": "Other",
    "public_score": 657.9,
    "status": "complete"
  },
  {
    "experiment": 61,
    "date": "2026-06-30",
    "profile": "Tomato Archaludon",
    "public_score": 920.8,
    "status": "complete"
  },
  {
    "experiment": 62,
    "date": "2026-07-01",
    "profile": "Tomato Archaludon",
    "public_score": 862.9,
    "status": "complete"
  },
  {
    "experiment": 63,
    "date": "2026-07-01",
    "profile": "Archaludon Metal",
    "public_score": 700.8,
    "status": "complete"
  },
  {
    "experiment": 64,
    "date": "2026-07-01",
    "profile": "Lucario",
    "public_score": 636.8,
    "status": "complete"
  },
  {
    "experiment": 65,
    "date": "2026-07-01",
    "profile": "Tomato Archaludon",
    "public_score": 948.4,
    "status": "complete"
  },
  {
    "experiment": 66,
    "date": "2026-07-01",
    "profile": "Tomato Archaludon",
    "public_score": 932.2,
    "status": "complete"
  },
  {
    "experiment": 67,
    "date": "2026-07-02",
    "profile": "Tomato Archaludon",
    "public_score": 766.0,
    "status": "complete"
  },
  {
    "experiment": 68,
    "date": "2026-07-02",
    "profile": "Archaludon Metal",
    "public_score": 657.4,
    "status": "complete"
  },
  {
    "experiment": 69,
    "date": "2026-07-02",
    "profile": "Alakazam",
    "public_score": 473.1,
    "status": "complete"
  },
  {
    "experiment": 70,
    "date": "2026-07-02",
    "profile": "Tomato Archaludon",
    "public_score": 927.5,
    "status": "complete"
  },
  {
    "experiment": 71,
    "date": "2026-07-02",
    "profile": "Tomato Archaludon",
    "public_score": 964.1,
    "status": "complete"
  },
  {
    "experiment": 72,
    "date": "2026-07-03",
    "profile": "Tomato Archaludon",
    "public_score": 657.0,
    "status": "complete"
  },
  {
    "experiment": 73,
    "date": "2026-07-03",
    "profile": "Archaludon Metal",
    "public_score": 719.2,
    "status": "complete"
  },
  {
    "experiment": 74,
    "date": "2026-07-03",
    "profile": "Lucario",
    "public_score": 812.8,
    "status": "complete"
  },
  {
    "experiment": 75,
    "date": "2026-07-03",
    "profile": "Tomato Archaludon",
    "public_score": 874.1,
    "status": "complete"
  },
  {
    "experiment": 76,
    "date": "2026-07-03",
    "profile": "Archaludon Metal",
    "public_score": 908.7,
    "status": "complete"
  },
  {
    "experiment": 77,
    "date": "2026-07-06",
    "profile": "Other",
    "public_score": 376.8,
    "status": "complete"
  },
  {
    "experiment": 78,
    "date": "2026-07-06",
    "profile": "Archaludon Metal",
    "public_score": 682.6,
    "status": "complete"
  },
  {
    "experiment": 79,
    "date": "2026-07-06",
    "profile": "Dragapult",
    "public_score": 885.4,
    "status": "complete"
  },
  {
    "experiment": 80,
    "date": "2026-07-06",
    "profile": "Archaludon Metal",
    "public_score": 902.6,
    "status": "complete"
  },
  {
    "experiment": 81,
    "date": "2026-07-06",
    "profile": "Tomato Archaludon",
    "public_score": 868.2,
    "status": "complete"
  },
  {
    "experiment": 82,
    "date": "2026-07-07",
    "profile": "Archaludon Metal",
    "public_score": 843.0,
    "status": "complete"
  },
  {
    "experiment": 83,
    "date": "2026-07-07",
    "profile": "Dragapult",
    "public_score": 768.2,
    "status": "complete"
  },
  {
    "experiment": 84,
    "date": "2026-07-07",
    "profile": "Lucario",
    "public_score": 647.6,
    "status": "complete"
  },
  {
    "experiment": 85,
    "date": "2026-07-07",
    "profile": "Archaludon Metal",
    "public_score": 890.2,
    "status": "complete"
  },
  {
    "experiment": 86,
    "date": "2026-07-07",
    "profile": "Tomato Archaludon",
    "public_score": 860.2,
    "status": "complete"
  },
  {
    "experiment": 87,
    "date": "2026-07-08",
    "profile": "Alakazam",
    "public_score": 660.8,
    "status": "complete"
  },
  {
    "experiment": 88,
    "date": "2026-07-08",
    "profile": "Archaludon Metal",
    "public_score": 614.2,
    "status": "complete"
  },
  {
    "experiment": 89,
    "date": "2026-07-08",
    "profile": "Tomato Archaludon",
    "public_score": 661.7,
    "status": "complete"
  },
  {
    "experiment": 90,
    "date": "2026-07-08",
    "profile": "Dragapult",
    "public_score": 677.6,
    "status": "complete"
  },
  {
    "experiment": 91,
    "date": "2026-07-08",
    "profile": "LLCC Meta A Stable",
    "public_score": 900.7,
    "status": "complete"
  },
  {
    "experiment": 92,
    "date": "2026-07-09",
    "profile": "LLCC Meta A Stable",
    "public_score": 743.6,
    "status": "complete"
  },
  {
    "experiment": 94,
    "date": "2026-07-09",
    "profile": "Archaludon Metal",
    "public_score": 619.9,
    "status": "complete"
  },
  {
    "experiment": 95,
    "date": "2026-07-09",
    "profile": "Dragapult",
    "public_score": 711.8,
    "status": "complete"
  },
  {
    "experiment": 96,
    "date": "2026-07-09",
    "profile": "Tomato Archaludon",
    "public_score": 855.1,
    "status": "complete"
  },
  {
    "experiment": 97,
    "date": "2026-07-10",
    "profile": "LLCC Meta A Stable",
    "public_score": 743.3,
    "status": "complete"
  },
  {
    "experiment": 98,
    "date": "2026-07-10",
    "profile": "Dragapult",
    "public_score": 646.5,
    "status": "complete"
  },
  {
    "experiment": 99,
    "date": "2026-07-10",
    "profile": "Dragapult",
    "public_score": 499.4,
    "status": "complete"
  },
  {
    "experiment": 100,
    "date": "2026-07-10",
    "profile": "Tomato Archaludon",
    "public_score": 834.5,
    "status": "complete"
  },
  {
    "experiment": 101,
    "date": "2026-07-10",
    "profile": "LLCC Meta A Stable",
    "public_score": 741.2,
    "status": "complete"
  },
  {
    "experiment": 102,
    "date": "2026-07-11",
    "profile": "Tomato Archaludon",
    "public_score": 725.3,
    "status": "complete"
  },
  {
    "experiment": 103,
    "date": "2026-07-11",
    "profile": "LLCC Meta A Stable",
    "public_score": 855.4,
    "status": "complete"
  },
  {
    "experiment": 104,
    "date": "2026-07-11",
    "profile": "Tomato Archaludon",
    "public_score": 772.2,
    "status": "complete"
  },
  {
    "experiment": 105,
    "date": "2026-07-11",
    "profile": "LLCC Meta A Stable",
    "public_score": 874.6,
    "status": "complete"
  },
  {
    "experiment": 106,
    "date": "2026-07-11",
    "profile": "Tomato Archaludon",
    "public_score": 806.7,
    "status": "complete"
  },
  {
    "experiment": 107,
    "date": "2026-07-12",
    "profile": "Great Tusk / Crustle",
    "public_score": 964.3,
    "status": "complete"
  },
  {
    "experiment": 108,
    "date": "2026-07-12",
    "profile": "Tomato Archaludon",
    "public_score": 657.2,
    "status": "complete"
  },
  {
    "experiment": 109,
    "date": "2026-07-12",
    "profile": "LLCC Meta A Stable",
    "public_score": 647.6,
    "status": "complete"
  },
  {
    "experiment": 110,
    "date": "2026-07-12",
    "profile": "Tomato Archaludon",
    "public_score": 818.1,
    "status": "complete"
  },
  {
    "experiment": 111,
    "date": "2026-07-12",
    "profile": "Great Tusk / Crustle",
    "public_score": 769.7,
    "status": "complete"
  },
  {
    "experiment": 112,
    "date": "2026-07-13",
    "profile": "Great Tusk / Crustle",
    "public_score": 397.1,
    "status": "complete"
  },
  {
    "experiment": 113,
    "date": "2026-07-13",
    "profile": "LLCC Meta A Stable",
    "public_score": 709.5,
    "status": "complete"
  },
  {
    "experiment": 114,
    "date": "2026-07-13",
    "profile": "Tomato Archaludon",
    "public_score": 910.9,
    "status": "complete"
  },
  {
    "experiment": 115,
    "date": "2026-07-13",
    "profile": "LLCC Meta A Stable",
    "public_score": 879.2,
    "status": "complete"
  },
  {
    "experiment": 116,
    "date": "2026-07-13",
    "profile": "Tomato Archaludon",
    "public_score": 840.9,
    "status": "complete"
  },
  {
    "experiment": 117,
    "date": "2026-07-14",
    "profile": "Alakazam",
    "public_score": 860.3,
    "status": "complete"
  },
  {
    "experiment": 118,
    "date": "2026-07-14",
    "profile": "Tomato Archaludon",
    "public_score": 641.4,
    "status": "complete"
  },
  {
    "experiment": 119,
    "date": "2026-07-14",
    "profile": "LLCC Meta A Stable",
    "public_score": 675.5,
    "status": "complete"
  },
  {
    "experiment": 120,
    "date": "2026-07-14",
    "profile": "Tomato Archaludon",
    "public_score": 847.1,
    "status": "complete"
  },
  {
    "experiment": 121,
    "date": "2026-07-14",
    "profile": "Alakazam",
    "public_score": 928.2,
    "status": "complete"
  },
  {
    "experiment": 122,
    "date": "2026-07-15",
    "profile": "Alakazam",
    "public_score": 709.0,
    "status": "complete"
  },
  {
    "experiment": 123,
    "date": "2026-07-15",
    "profile": "Tomato Archaludon",
    "public_score": 755.1,
    "status": "complete"
  },
  {
    "experiment": 124,
    "date": "2026-07-15",
    "profile": "LLCC Meta A Stable",
    "public_score": 662.4,
    "status": "complete"
  },
  {
    "experiment": 125,
    "date": "2026-07-15",
    "profile": "Alakazam",
    "public_score": 905.8,
    "status": "complete"
  },
  {
    "experiment": 126,
    "date": "2026-07-15",
    "profile": "Tomato Archaludon",
    "public_score": 800.2,
    "status": "complete"
  },
  {
    "experiment": 127,
    "date": "2026-07-16",
    "profile": "Alakazam",
    "public_score": 674.4,
    "status": "complete"
  },
  {
    "experiment": 128,
    "date": "2026-07-16",
    "profile": "Tomato Archaludon",
    "public_score": 618.2,
    "status": "complete"
  },
  {
    "experiment": 129,
    "date": "2026-07-16",
    "profile": "LLCC Meta A Stable",
    "public_score": 847.2,
    "status": "complete"
  },
  {
    "experiment": 130,
    "date": "2026-07-16",
    "profile": "Tomato Archaludon",
    "public_score": 797.4,
    "status": "complete"
  },
  {
    "experiment": 131,
    "date": "2026-07-16",
    "profile": "LLCC Meta A Stable",
    "public_score": 892.6,
    "status": "complete"
  },
  {
    "experiment": 132,
    "date": "2026-07-17",
    "profile": "Alakazam",
    "public_score": 955.6,
    "status": "complete"
  },
  {
    "experiment": 133,
    "date": "2026-07-17",
    "profile": "Starmie",
    "public_score": 500.8,
    "status": "complete"
  },
  {
    "experiment": 134,
    "date": "2026-07-17",
    "profile": "Lucario",
    "public_score": 854.0,
    "status": "complete"
  },
  {
    "experiment": 135,
    "date": "2026-07-17",
    "profile": "LLCC Meta A Stable",
    "public_score": 753.2,
    "status": "complete"
  },
  {
    "experiment": 136,
    "date": "2026-07-17",
    "profile": "Alakazam",
    "public_score": 828.7,
    "status": "complete"
  },
  {
    "experiment": 137,
    "date": "2026-07-18",
    "profile": "Archaludon Metal",
    "public_score": 796.4,
    "status": "complete"
  },
  {
    "experiment": 138,
    "date": "2026-07-18",
    "profile": "Other",
    "public_score": 568.3,
    "status": "complete"
  },
  {
    "experiment": 139,
    "date": "2026-07-18",
    "profile": "Tomato Archaludon",
    "public_score": 764.5,
    "status": "complete"
  },
  {
    "experiment": 140,
    "date": "2026-07-18",
    "profile": "Alakazam",
    "public_score": 773.1,
    "status": "complete"
  },
  {
    "experiment": 141,
    "date": "2026-07-18",
    "profile": "Lucario",
    "public_score": 736.4,
    "status": "complete"
  },
  {
    "experiment": 142,
    "date": "2026-07-19",
    "profile": "Other",
    "public_score": 665.3,
    "status": "complete"
  },
  {
    "experiment": 143,
    "date": "2026-07-19",
    "profile": "Alakazam",
    "public_score": 729.6,
    "status": "complete"
  },
  {
    "experiment": 144,
    "date": "2026-07-19",
    "profile": "Tomato Archaludon",
    "public_score": 607.2,
    "status": "complete"
  },
  {
    "experiment": 145,
    "date": "2026-07-19",
    "profile": "Tomato Archaludon",
    "public_score": 828.7,
    "status": "complete"
  },
  {
    "experiment": 146,
    "date": "2026-07-19",
    "profile": "Alakazam",
    "public_score": 763.8,
    "status": "complete"
  },
  {
    "experiment": 147,
    "date": "2026-07-20",
    "profile": "Behavior Cloning",
    "public_score": 726.8,
    "status": "complete"
  },
  {
    "experiment": 148,
    "date": "2026-07-20",
    "profile": "Archaludon Metal",
    "public_score": 660.9,
    "status": "complete"
  },
  {
    "experiment": 149,
    "date": "2026-07-20",
    "profile": "Tomato Archaludon",
    "public_score": 453.0,
    "status": "complete"
  },
  {
    "experiment": 150,
    "date": "2026-07-20",
    "profile": "Alakazam",
    "public_score": 848.1,
    "status": "complete"
  },
  {
    "experiment": 151,
    "date": "2026-07-20",
    "profile": "Tomato Archaludon",
    "public_score": 777.6,
    "status": "complete"
  },
  {
    "experiment": 152,
    "date": "2026-07-21",
    "profile": "Lucario",
    "public_score": 501.1,
    "status": "complete"
  },
  {
    "experiment": 153,
    "date": "2026-07-21",
    "profile": "Alakazam",
    "public_score": 823.2,
    "status": "complete"
  },
  {
    "experiment": 154,
    "date": "2026-07-21",
    "profile": "Tomato Archaludon",
    "public_score": 810.0,
    "status": "complete"
  },
  {
    "experiment": 155,
    "date": "2026-07-21",
    "profile": "Alakazam",
    "public_score": 823.0,
    "status": "complete"
  },
  {
    "experiment": 156,
    "date": "2026-07-21",
    "profile": "Tomato Archaludon",
    "public_score": 818.8,
    "status": "complete"
  },
  {
    "experiment": 157,
    "date": "2026-07-22",
    "profile": "Alakazam",
    "public_score": 725.5,
    "status": "complete"
  },
  {
    "experiment": 158,
    "date": "2026-07-22",
    "profile": "Alakazam",
    "public_score": 643.9,
    "status": "complete"
  },
  {
    "experiment": 159,
    "date": "2026-07-22",
    "profile": "Tomato Archaludon",
    "public_score": 642.8,
    "status": "complete"
  },
  {
    "experiment": 160,
    "date": "2026-07-22",
    "profile": "Alakazam",
    "public_score": 640.3,
    "status": "complete"
  },
  {
    "experiment": 161,
    "date": "2026-07-22",
    "profile": "Tomato Archaludon",
    "public_score": 600.0,
    "status": "complete"
  },
  {
    "experiment": 162,
    "date": "2026-07-23",
    "profile": "Marnie Grimmsnarl",
    "public_score": 630.6,
    "status": "complete"
  },
  {
    "experiment": 163,
    "date": "2026-07-23",
    "profile": "Alakazam",
    "public_score": 727.0,
    "status": "complete"
  },
  {
    "experiment": 164,
    "date": "2026-07-23",
    "profile": "Alakazam",
    "public_score": 860.6,
    "status": "complete"
  },
  {
    "experiment": 165,
    "date": "2026-07-23",
    "profile": "Great Tusk / Crustle",
    "public_score": 625.4,
    "status": "complete"
  },
  {
    "experiment": 166,
    "date": "2026-07-24",
    "profile": "Tomato Archaludon",
    "public_score": 541.9,
    "status": "complete"
  },
  {
    "experiment": 167,
    "date": "2026-07-24",
    "profile": "Alakazam",
    "public_score": 679.7,
    "status": "complete"
  },
  {
    "experiment": 168,
    "date": "2026-07-24",
    "profile": "LLCC Meta A Stable",
    "public_score": 471.0,
    "status": "complete"
  },
  {
    "experiment": 169,
    "date": "2026-07-24",
    "profile": "Alakazam",
    "public_score": 745.5,
    "status": "complete"
  },
  {
    "experiment": 170,
    "date": "2026-07-24",
    "profile": "Archaludon Metal",
    "public_score": 616.7,
    "status": "complete"
  }
]
df = pd.DataFrame(records).sort_values('experiment').reset_index(drop=True)
df.tail(10)

# %% [notebook cell 5]
recent = df.tail(20).copy()
fig, ax = plt.subplots(figsize=(12, 5.5))
for profile, group in recent.groupby('profile', sort=False):
    ax.plot(group['experiment'], group['public_score'], marker='o', linewidth=2, label=profile)
ax.set_title('Public score by experiment: latest 20 scored runs')
ax.set_xlabel('Experiment')
ax.set_ylabel('Public score')
ax.grid(alpha=0.25)
ax.legend(loc='best', frameon=False)
plt.tight_layout()
plt.show()

# %% [notebook cell 7]
summary = (df.tail(30).groupby('profile', as_index=False)
           .agg(runs=('experiment', 'count'), mean_score=('public_score', 'mean'),
                best_score=('public_score', 'max'), latest_score=('public_score', 'last'))
           .sort_values(['best_score', 'mean_score'], ascending=False))
summary.style.format({'mean_score': '{:.1f}', 'best_score': '{:.1f}', 'latest_score': '{:.1f}'})

# %% [notebook cell 9]
latest = df[df['date'] == '2026-07-24'].copy()
latest[['experiment', 'profile', 'public_score', 'status']].reset_index(drop=True)
