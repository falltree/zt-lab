#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
自动执行引擎 - Pipeline 系统
"""


class Pipeline:
    def __init__(self, modules):
        self.modules = sorted(modules, key=lambda x: x.get("priority", 100))

    def run(self, df=None):
        result = df
        
        for m in self.modules:
            print(f"[PIPELINE] Running: {m['name']} (priority: {m.get('priority', 100)})")
            
            try:
                if df is None:
                    result = m["run"]()
                else:
                    result = m["run"](result)
            except Exception as e:
                print(f"[PIPELINE] Error in {m['name']}: {e}")
                raise
                
        return result
