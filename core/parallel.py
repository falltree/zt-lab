#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
并行调度系统
"""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor


def run_parallel(func, items, max_workers=5, use_threads=False):
    """
    并行执行函数
    
    Args:
        func: 要执行的函数
        items: 输入项列表
        max_workers: 最大工作进程/线程数
        use_threads: 是否使用线程池（否则使用进程池）
    
    Returns:
        结果列表
    """
    Executor = ThreadPoolExecutor if use_threads else ProcessPoolExecutor
    
    with Executor(max_workers=max_workers) as exe:
        results = list(exe.map(func, items))
    
    return results
