import math
import re
from urllib.parse import urlencode

from bs4 import BeautifulSoup
import numpy as np
from PIL import Image
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="個体値一括チェッカー", layout="centered")

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.2rem;
        padding-left: 0.6rem;
        padding-right: 0.6rem;
        max-width: 560px;
    }
    .iv-badge {
        display: inline-block;
        background: #eef2ff;
        color: #1e3a8a;
        border: 1px solid #c7d2fe;
        border-radius: 999px;
        padding: 0.25rem 0.75rem;
        font-weight: 700;
        font-size: 0.92rem;
        margin-bottom: 0.6rem;
    }
    .circle-row {
        display: flex;
        flex-direction: row;
        flex-wrap: wrap;
        gap: 6px;
        align-items: center;
        margin-top: 4px;
        margin-bottom: 10px;
    }
    .circle-num {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 30px;
        height: 30px;
        border-radius: 50%;
        font-size: 0.85rem;
        font-weight: 700;
        border: 1.5px solid #94a3b8;
        background: #ffffff;
        color: #1e293b;
        writing-mode: horizontal-tb;
    }
    .circle-num.active {
        background: #2563eb;
        border-color: #2563eb;
        color: #ffffff;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

CPM = {
    1: 0.094,
    5: 0.27358,
    10: 0.4225,
    15: 0.51739,
    20: 0.5974,
    25: 0.66793,
    30: 0.7317,
    35: 0.76156,
    40: 0.7903,
    45: 0.8153,
    50: 0.8403,
    55: 0.8653,
}


def get_cpm(pl):
  if pl in CPM:
    return CPM[pl]
  ks
