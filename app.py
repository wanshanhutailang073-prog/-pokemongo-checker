import math
import re
from urllib.parse import parse_qs, urlparse

from bs4 import BeautifulSoup
import numpy as np
import pandas as pd
from PIL import Image
import requests
import streamlit as st

st.set_page_config(page_title="みんポケ・9db一括チェッカー", layout="centered")

if "best_records" not in st.session_state:
  st.session_state.best_records = {}
if "url_input" not in st.session_state:
  st.session_state.url_input = ""
if "url_history" not in st.session_state:
  st.session_state.url_history = []
if "input_gen" not in st.session_state:
  st.session_state.input_gen = 0
if "last_url" not in st.session_state:
  st.session_state.last_url = ""


def reset_inputs():
  """スクショ画像と手書き入力を一括クリア"""
  st.session_state.input_gen += 1


def on_url_change():
  """URL入力欄が変更されたら画像と手書き入力もクリア"""
  new_url = st.session_state.url_input.strip()
  if new_url != st.session_state.last_url:
    st.session_state.last_url = new_url
    reset_inputs()


def clear_url():
  """URL欄の✕ボタン：URL・画像・手書き入力をすべてクリア"""
  st.session_state.url_input = ""
  st.session_state.last_url = ""
  reset_inputs()


def select_url_and_reset(target_url):
  """履歴や保存リストからURLをセットし、画像と手書き入力をクリア"""
  st.session_state.url_input = target_url
  st.session_state.last_url = target_url
  reset_inputs()


def add_url_history(u, label):
  """使ったURLとポケモン名を履歴の先頭に追加（重複は最新に更新）"""
  u = u.strip()
  if not u.startswith("http"):
    return
  disp = label.strip() if label and label.strip() else u
  hist = [x for x in st.session_state.url_history if x["url"] != u]
  hist.insert(0, {"url": u, "label": disp})
  st.session_state.url_history = hist[:25]


CPM = {
    1: 0.094,
    5: 0.27358,
    10: 0.4225,
    15: 0.51739,
    20: 0.5974,
    25:
