#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
最终更新CS，补全到2026-04-30
"""
import sys
import os
sys.path.insert(0, '/home/falltree/zt-lab')

from utils.config import load_config
from datahub import DataHub

config = load_config()
dh = DataHub(config)

print("="*80)
print("最终更新CS，补全到2026-04-30")
print("="*80)
dh.update("cs", "daily", confirm=True)

print("="*80)
print("CS更新完成！")
print("="*80)
