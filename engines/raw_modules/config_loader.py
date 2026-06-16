#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置加载模块
"""
import yaml
from pathlib import Path
from utils.config import load_config

# 全局配置
_config = None


def get_config():
    global _config
    if _config is None:
        _config = load_config()
    return _config


def register():
    return {
        "name": "config_loader",
        "priority": 1,
        "run": run,
        "get_config": get_config
    }


def run(_=None):
    """加载配置并返回"""
    return get_config()
