
from pathlib import Path
import random
from datetime import date

def debug_scan():
    print('=' * 80)
    print('Debug扫描函数')
    print('=' * 80)

    tdx_dir = Path('/home/falltree/tdxraw/daily')
    tdx_files = list(tdx_dir.glob('*.txt'))
    print(f'找到 {len(tdx_files)} 个txt文件')
    
    random.shuffle(tdx_files)
    latest_date = None
    scan_count = 0
    max_scan = min(300, len(tdx_files))
    
    for file_path in tdx_files[:max_scan]:
        scan_count += 1
        
        if scan_count % 50 == 0:
            print(f'  扫描了 {scan_count} 个文件...')
        
        try:
            with open(file_path, 'r', encoding='gbk', errors='ignore') as f:
                lines = f.readlines()
            
            if len(lines) < 3:
                continue
            
            # 逆序找
            for line in reversed(lines[2:]):
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                
                fields = line.split()
                if len(fields) < 8:
                    continue
                
                date_str = fields[0]
                
                try:
                    date_parts = date_str.split('/')
                    if len(date_parts) == 3:
                        year = int(date_parts[0])
                        month = int(date_parts[1])
                        day = int(date_parts[2])
                        file_date = date(year, month, day)
                        
                        if latest_date is None or file_date > latest_date:
                            latest_date = file_date
                            print(f'  ✅ 找到更新日期: {file_date} ({file_path.name})')
                        
                        break  # 找到这个文件最新的，就下一个文件
                except Exception as e:
                    continue
        
        except Exception as e:
            continue
    
    print('=' * 80)
    print(f'最终结果: {latest_date}')
    print(f'扫描文件数: {scan_count}')
    print('=' * 80)

if __name__ == '__main__':
    debug_scan()
