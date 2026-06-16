#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试完整的update检查
"""
import sys
import os
sys.path.insert(0, '/home/falltree/zt-lab')

from utils.config import load_config
from datahub import DataHub

config = load_config()
dh = DataHub(config)

print("="*80)
print("测试完整的update检查（confirm=False）")
print("="*80)

# 测试完整检查
dh.update('all', 'daily', confirm=False)
