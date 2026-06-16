// 量化选股系统 - 前端
class TrainHubApp {
    constructor() {
        this.availableDates = new Set();
        this.evolveAvailableDates = new Set();
        this.currentYear = 2026;
        this.currentMonth = 5;
        this.selectedDate = null;
        this.dashboardData = null;
        this.currentSubtab = 'alpha';
        this.init();
    }

    async init() {
        await this.fetchAvailableDates();
        this.bindEvents();
        this.renderCalendar();
        this.loadDashboard();

        if (this.availableDates.size > 0) {
            const sorted = Array.from(this.availableDates).sort().reverse();
            const latest = sorted[0];
            const [y, m] = latest.split('-').map(Number);
            this.currentYear = y;
            this.currentMonth = m;
            this.renderCalendar();
            this.selectDate(latest);
        }
    }

    async fetchAvailableDates() {
        try {
            const r = await fetch('/api/available-dates');
            const d = await r.json();
            if (d.success) {
                this.availableDates = new Set(d.dates);
                this.evolveAvailableDates = new Set(d.dates);
            }
        } catch (e) { console.error('fetchAvailableDates:', e); }
    }

    getActiveDates() {
        return this.currentSubtab === 'evolve' ? this.evolveAvailableDates : this.availableDates;
    }

    bindEvents() {
        // Tab navigation
        document.querySelectorAll('.tab-btn').forEach(btn => {
            btn.addEventListener('click', () => {
                document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
                document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
                btn.classList.add('active');
                document.getElementById('panel-' + btn.dataset.tab).classList.add('active');
            });
        });

        // Sub-tab navigation (Alpha/Evolve)
        document.querySelectorAll('.sub-tab-btn').forEach(btn => {
            btn.addEventListener('click', () => {
                document.querySelectorAll('.sub-tab-btn').forEach(b => b.classList.remove('active'));
                document.querySelectorAll('.subtab-panel').forEach(p => p.classList.remove('active'));
                btn.classList.add('active');
                this.currentSubtab = btn.dataset.subtab;
                document.getElementById('subtab-' + btn.dataset.subtab).classList.add('active');
                this.renderCalendar();
            });
        });

        // Calendar
        document.querySelectorAll('.month-btn').forEach(btn => {
            btn.addEventListener('click', () => {
                this.currentMonth = parseInt(btn.dataset.month);
                this.renderCalendar();
                this.updateMonthButtons();
            });
        });
        document.getElementById('prev-month').addEventListener('click', () => {
            this.currentMonth--;
            if (this.currentMonth < 1) { this.currentMonth = 12; this.currentYear--; }
            this.renderCalendar();
            this.updateMonthButtons();
        });
        document.getElementById('next-month').addEventListener('click', () => {
            this.currentMonth++;
            if (this.currentMonth > 12) { this.currentMonth = 1; this.currentYear++; }
            this.renderCalendar();
            this.updateMonthButtons();
        });
    }

    updateMonthButtons() {
        document.querySelectorAll('.month-btn').forEach(btn => {
            btn.classList.toggle('active', parseInt(btn.dataset.month) === this.currentMonth);
        });
    }

    renderCalendar() {
        const cal = document.getElementById('calendar');
        const title = document.getElementById('month-year-title');
        title.textContent = `${this.currentYear}-${String(this.currentMonth).padStart(2, '0')}`;
        cal.innerHTML = '';

        const activeDates = this.getActiveDates();

        ['日','一','二','三','四','五','六'].forEach(d => {
            const el = document.createElement('div');
            el.className = 'calendar-day';
            el.textContent = d;
            cal.appendChild(el);
        });

        const first = new Date(this.currentYear, this.currentMonth - 1, 1);
        const last = new Date(this.currentYear, this.currentMonth, 0);
        const startDay = first.getDay();
        const prevLast = new Date(this.currentYear, this.currentMonth - 1, 0).getDate();

        for (let i = startDay - 1; i >= 0; i--) {
            const el = document.createElement('div');
            el.className = 'calendar-date other-month';
            el.textContent = prevLast - i;
            cal.appendChild(el);
        }

        for (let day = 1; day <= last.getDate(); day++) {
            const ds = `${this.currentYear}-${String(this.currentMonth).padStart(2, '0')}-${String(day).padStart(2, '0')}`;
            const el = document.createElement('div');
            let cls = 'calendar-date';
            if (activeDates.has(ds)) cls += ' has-data';
            if (this.selectedDate === ds) cls += ' selected';
            el.className = cls;
            el.textContent = day;
            if (activeDates.has(ds)) {
                el.addEventListener('click', () => this.selectDate(ds));
            }
            cal.appendChild(el);
        }

        const filled = startDay + last.getDate();
        const remaining = 42 - filled;
        for (let day = 1; day <= remaining; day++) {
            const el = document.createElement('div');
            el.className = 'calendar-date other-month';
            el.textContent = day;
            cal.appendChild(el);
        }
    }

    async selectDate(dateStr) {
        this.selectedDate = dateStr;
        this.renderCalendar();

        const [y, m, d] = dateStr.split('-');
        document.getElementById('current-date-display').textContent = `${y}-${parseInt(m)}-${parseInt(d)}`;

        const promises = [];

        // Alpha tab data
        if (this.availableDates.has(dateStr)) {
            promises.push(this.loadTop20(dateStr));
        } else {
            document.getElementById('stock-table-body').innerHTML = '<tr><td colspan="9" class="empty-state">该日期无Alpha预测数据</td></tr>';
        }

        // Evolve tab uses same data
        if (this.evolveAvailableDates.has(dateStr)) {
            promises.push(this.loadEvolveTop20(dateStr));
        } else {
            document.getElementById('evolve-table-body').innerHTML = '<tr><td colspan="8" class="empty-state">该日期无数据</td></tr>';
        }

        promises.push(this.loadRegime(dateStr));

        await Promise.all(promises);
    }

    // ---- Alpha Top20 ----
    async loadTop20(dateStr) {
        const tbody = document.getElementById('stock-table-body');
        try {
            tbody.innerHTML = '<tr><td colspan="9" class="empty-state">加载中...</td></tr>';
            const r = await fetch(`/api/top20/${dateStr}`);
            if (r.status === 202) {
                const d = await r.json();
                tbody.innerHTML = `<tr><td colspan="9" class="empty-state" style="color:#fbbf24">${d.error || '正在生成中...'}</td></tr>`;
                return;
            }
            const d = await r.json();
            if (d.success && d.data) {
                this.renderTop20(d.data, dateStr);
            } else {
                tbody.innerHTML = `<tr><td colspan="9" class="empty-state">${d.error || '暂无数据'}</td></tr>`;
            }
        } catch (e) {
            tbody.innerHTML = '<tr><td colspan="9" class="empty-state">加载失败</td></tr>';
        }
    }

    renderTop20(data, dateStr) {
        const tbody = document.getElementById('stock-table-body');
        document.getElementById('table-meta').textContent = `${dateStr} | ${data.length} 只股票`;

        tbody.innerHTML = data.map(s => {
            const pickClose = s.pick_close != null ? s.pick_close.toFixed(2) : '-';
            const latestClose = s.latest_close != null ? s.latest_close.toFixed(2) : '-';
            let changeCls = '';
            let changeTxt = '-';
            if (s.change_pct != null) {
                changeCls = s.change_pct > 0 ? 'pnl-positive' : s.change_pct < 0 ? 'pnl-negative' : '';
                const sign = s.change_pct > 0 ? '+' : '';
                changeTxt = sign + s.change_pct.toFixed(2) + '%';
            }
            const strategy = s.species_display_name || s.strategy || '-';
            const regime = s.species || s.regime || '-';
            return `<tr>
                <td>${s.rank}</td>
                <td><strong>${s.symbol}</strong></td>
                <td>${s.name || ''}</td>
                <td>${typeof s.score === 'number' ? s.score.toFixed(4) : s.score}</td>
                <td>${pickClose}</td>
                <td>${latestClose}</td>
                <td><span class="${changeCls}">${changeTxt}</span></td>
                <td>${strategy}</td>
                <td>${regime}</td>
            </tr>`;
        }).join('');
    }

    // ---- Evolve Top20 ----
    async loadEvolveTop20(dateStr) {
        const tbody = document.getElementById('evolve-table-body');
        const champInfo = document.getElementById('champion-info');
        try {
            tbody.innerHTML = '<tr><td colspan="9" class="empty-state">加载中...</td></tr>';
            const r = await fetch(`/api/top20/${dateStr}`);
            const d = await r.json();
            if (d.success && d.data) {
                // Reuse same data, render in evolve format
                champInfo.textContent = '';
                const snapshot = d.snapshot || {};
                const regimeNameMap = {bull:'牛市猎手', bear:'熊市守护', sideways:'震荡适应', volatile:'波动收割'};
                champInfo.innerHTML = `<span style="color:#94a3b8;font-size:12px">Regime: ${regimeNameMap[snapshot.market_regime] || snapshot.market_regime} | Alpha: ${(snapshot.alpha_ret||0).toFixed(4)}%</span>`;

                tbody.innerHTML = d.data.map(s => {
                    const pickClose = s.pick_close != null ? s.pick_close.toFixed(2) : '-';
                    const latestClose = s.latest_close != null ? s.latest_close.toFixed(2) : '-';
                    let changeCls = '';
                    let changeTxt = '-';
                    if (s.change_pct != null) {
                        changeCls = s.change_pct > 0 ? 'pnl-positive' : s.change_pct < 0 ? 'pnl-negative' : '';
                        const sign = s.change_pct > 0 ? '+' : '';
                        changeTxt = sign + s.change_pct.toFixed(2) + '%';
                    }
                    const spName = s.species_display_name || '-';
                    return `<tr>
                        <td>${s.rank}</td>
                        <td><strong>${s.symbol}</strong></td>
                        <td>${s.name || ''}</td>
                        <td>${typeof s.score === 'number' ? s.score.toFixed(4) : s.score}</td>
                        <td><span style="color:#f1f5f9">1天</span></td>
                        <td>${pickClose}</td>
                        <td>${latestClose}</td>
                        <td><span class="${changeCls}">${changeTxt}</span></td>
                        <td style="font-size:11px;color:#94a3b8">${spName}</td>
                    </tr>`;
                }).join('');
            } else {
                tbody.innerHTML = `<tr><td colspan="9" class="empty-state">${d.error || '暂无数据'}</td></tr>`;
                champInfo.textContent = '';
            }
        } catch (e) {
            tbody.innerHTML = '<tr><td colspan="9" class="empty-state">加载失败</td></tr>';
            champInfo.textContent = '';
        }
    }

    // ---- Dashboard ----
    async loadDashboard() {
        try {
            const r = await fetch('/api/dashboard');
            const d = await r.json();
            if (d.success) {
                this.dashboardData = d.data;
                this.renderDashboard(d.data);
            }
        } catch (e) { console.error('loadDashboard:', e); }
    }

    renderDashboard(data) {
        const mi = document.getElementById('dash-model-info');
        mi.innerHTML = `
            <div><span class="label">最新日期: </span><span class="value">${data.latest_date || 'N/A'}</span></div>
            <div><span class="label">系统版本: </span><span class="value">ACOS 2.1</span></div>
            <div><span class="label">总天数: </span><span class="value">${data.total_days || 'N/A'}</span></div>
            <div><span class="label">市场状态: </span><span class="value">${data.current_regime || 'N/A'}</span></div>
        `;

        const fi = document.getElementById('dash-features');
        fi.innerHTML = `
            <div><span class="label">日均Alpha: </span><span class="value" style="color:#10b981">${(data.mean_alpha || 0).toFixed(4)}%</span></div>
            <div><span class="label">日均Diff: </span><span class="value" style="color:${(data.mean_diff||0) > 0 ? '#10b981' : '#ef4444'}">${(data.mean_diff || 0).toFixed(4)}%</span></div>
            <div><span class="label">胜率: </span><span class="value">${(data.win_rate || 0).toFixed(1)}%</span></div>
        `;

        const di = document.getElementById('dash-dist');
        di.innerHTML = '<div>暂无分布数据</div>';

        const ri = document.getElementById('dash-regime-weights');
        ri.innerHTML = '<div>暂无市场状态权重</div>';

        if (data.current_regime) {
            const regimeNameMap = {bull:'牛市', bear:'熊市', sideways:'震荡', volatile:'高波动'};
            document.getElementById('regime-badge').textContent = regimeNameMap[data.current_regime] || data.current_regime;
        }
    }

    // ---- Diagnostics ----
    async loadDiagnostics(dateStr) {
        try {
            const r = await fetch(`/api/prediction/diagnostics/${dateStr}`);
            const d = await r.json();
            if (d.success) this.renderDiagnostics(d.data, dateStr);
        } catch (e) { console.error('loadDiagnostics:', e); }
    }

    renderDiagnostics(diag, dateStr) {
        const el = document.getElementById('diag-content');
        if (!diag || diag.score_std === undefined) {
            el.innerHTML = '<div>该日期暂无诊断数据</div>';
            return;
        }

        const maxScore = Math.max(Math.abs(diag.score_min || 0), Math.abs(diag.score_max || 0));
        const rangeScale = maxScore > 0 ? 100 / maxScore : 1;

        el.innerHTML = `
            <h4 style="color:#93c5fd;margin-bottom:16px">${dateStr} 预测分布诊断</h4>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:20px">
                <div>
                    <div><span class="label">股票数: </span><span class="value">${diag.n_stocks}</span></div>
                    <div><span class="label">评分均值: </span><span class="value">${diag.score_mean?.toFixed(6)}</span></div>
                    <div><span class="label">评分标准差: </span><span class="value">${diag.score_std?.toFixed(6)}</span></div>
                    <div><span class="label">评分范围: </span><span class="value">[${diag.score_min?.toFixed(6)}, ${diag.score_max?.toFixed(6)}]</span></div>
                    <div><span class="label">四分位距: </span><span class="value">${diag.score_iqr?.toFixed(6)}</span></div>
                </div>
                <div>
                    <div><span class="label">P10: </span><span class="value">${diag.p10?.toFixed(6)}</span></div>
                    <div><span class="label">P25: </span><span class="value">${diag.p25?.toFixed(6)}</span></div>
                    <div><span class="label">P50: </span><span class="value">${diag.p50?.toFixed(6)}</span></div>
                    <div><span class="label">P75: </span><span class="value">${diag.p75?.toFixed(6)}</span></div>
                    <div><span class="label">P90: </span><span class="value">${diag.p90?.toFixed(6)}</span></div>
                </div>
            </div>
            <div style="margin-top:20px">
                <div class="dist-bar-container">
                    <div class="dist-bar-label"><span>Top20均值</span><span>${diag.top20_mean?.toFixed(6)}</span></div>
                    <div class="dist-bar"><div class="dist-bar-fill green" style="width:${Math.min(Math.abs(diag.top20_mean||0)*rangeScale,100)}%"></div></div>
                </div>
                <div class="dist-bar-container">
                    <div class="dist-bar-label"><span>底部20均值</span><span>${diag.bottom20_mean?.toFixed(6)}</span></div>
                    <div class="dist-bar"><div class="dist-bar-fill red" style="width:${Math.min(Math.abs(diag.bottom20_mean||0)*rangeScale,100)}%"></div></div>
                </div>
                <div class="dist-bar-container">
                    <div class="dist-bar-label"><span>顶底差距</span><span>${diag.top_bottom_gap?.toFixed(6)}</span></div>
                    <div class="dist-bar"><div class="dist-bar-fill blue" style="width:${Math.min(diag.top_bottom_gap*rangeScale,100)}%"></div></div>
                </div>
                <div class="dist-bar-container">
                    <div class="dist-bar-label"><span>Top20评分标准差</span><span>${diag.top20_score_std?.toFixed(6)}</span></div>
                    <div class="dist-bar"><div class="dist-bar-fill yellow" style="width:${Math.min(diag.top20_score_std*rangeScale*5,100)}%"></div></div>
                </div>
            </div>
            <div style="margin-top:20px;font-size:16px">
                <span class="label">健康状态: </span>
                <span class="${diag.is_healthy ? 'health-ok' : 'health-bad'}" style="font-size:18px">${diag.is_healthy ? '健康' : '坍缩警告'}</span>
            </div>
        `;
    }

    // ---- Regime ----
    async loadRegime(dateStr) {
        try {
            const r = await fetch(`/api/regime/${dateStr}`);
            const d = await r.json();
            if (d.success) this.renderRegime(d.data, dateStr);
        } catch (e) { console.error('loadRegime:', e); }
    }

    renderRegime(data, dateStr) {
        const el = document.getElementById('regime-content');
        if (!data) { el.innerHTML = '<div>暂无市场状态数据</div>'; return; }

        const regimeNameMap = {bull:'牛市', bear:'熊市', sideways:'震荡', volatile:'高波动', squeeze:'震荡', momentum:'动量'};
        const regime = data.dominant_regime || 'N/A';
        const riskMap = {risk_on:'Risk On', neutral:'中性', risk_off:'Risk Off'};
        const risk = data.risk_appetite || 'neutral';

        el.innerHTML = `
            <h4 style="color:#93c5fd;margin-bottom:16px">${dateStr} 市场状态分析</h4>
            <div><span class="label">主导状态: </span><span class="value" style="font-size:16px">${regimeNameMap[regime] || regime}</span></div>
            <div><span class="label">风险偏好: </span><span class="value" style="font-size:16px;color:${risk === 'risk_on' ? '#10b981' : risk === 'risk_off' ? '#ef4444' : '#fbbf24'}">${riskMap[risk] || risk}</span></div>
            <div style="margin-top:12px"><span class="label">Alpha收益: </span><span class="value" style="color:#10b981">${(data.alpha_ret || 0).toFixed(4)}%</span></div>
            <div><span class="label">Random收益: </span><span class="value" style="color:#94a3b8">${(data.random_ret || 0).toFixed(4)}%</span></div>
            <div><span class="label">超额Diff: </span><span class="value" style="color:${(data.diff||0) > 0 ? '#10b981' : '#ef4444'}">${(data.diff || 0).toFixed(4)}%</span></div>
        `;
    }

    // ---- Model ----
    async loadModelInfo() {
        try {
            const r = await fetch('/api/model/current');
            const d = await r.json();
            if (d.success) this.renderModel(d.data);
            else document.getElementById('model-content').innerHTML = '<div>暂无生产模型</div>';
        } catch (e) {
            document.getElementById('model-content').innerHTML = '<div>模型信息不可用</div>';
        }
    }

    renderModel(data) {
        const el = document.getElementById('model-content');
        let html = '';
        for (const [name, info] of Object.entries(data || {})) {
            html += `<div style="margin-bottom:20px">
                <h4 style="color:#93c5fd">${name}</h4>
                <div><span class="label">版本: </span><span class="value">${info.version || 'N/A'}</span></div>
                <div><span class="label">状态: </span><span class="value">${info.status || 'N/A'}</span></div>
                <div><span class="label">创建时间: </span><span class="value">${info.created_at || 'N/A'}</span></div>`;
            if (info.metrics) {
                for (const [k, v] of Object.entries(info.metrics)) {
                    html += `<div><span class="label">${k}: </span><span class="value">${typeof v === 'number' ? v.toFixed(4) : v}</span></div>`;
                }
            }
            html += '</div>';
        }
        el.innerHTML = html || '<div>暂无模型数据</div>';
    }
}

document.addEventListener('DOMContentLoaded', () => new TrainHubApp());
