
test_line = '2026/05/11\t31.41\t33.16\t30.90\t32.82\t3267400\t105714344.00\n'
print('原始行:', repr(test_line))

line = test_line.strip()
print('strip后:', repr(line))

fields = line.split()  # 默认按任何空白（包括\t）分割
print('split后:', fields)
print('len(fields):', len(fields))

date_str = fields[0]
print('date_str:', date_str)
date_parts = date_str.split('/')
print('date_parts:', date_parts)

year = int(date_parts[0])
month = int(date_parts[1])
day = int(date_parts[2])

from datetime import date
file_date = date(year, month, day)

print('解析结果:', file_date)
