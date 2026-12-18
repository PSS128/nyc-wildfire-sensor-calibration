"""Render Holder ambient-calibrated equations evaluated during F1 and F2."""
import sys as _sys
from pathlib import Path as _BootstrapPath
_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[2]))
from project_paths import PROJECT_ROOT, project_path, relative_key, manifest_hashes, rewrite_document_links
import json
from pathlib import Path
import fitz
ROOT = Path(__file__).resolve().parent
INK = (0.1, 0.16, 0.22)
GRAY = (0.3, 0.35, 0.39)
ACCENT = (0.35, 0.18, 0.48)
PALE = (0.97, 0.95, 0.98)
PAGE_WIDTH, PAGE_HEIGHT, MARGIN = (792, 612, 28)
CONTENT_WIDTH = PAGE_WIDTH - 2 * MARGIN
TABLE_METRICS = [('MAE', 'MAE', 2), ('RMSE', 'RMSE', 2), ('MBE', 'MBE', 2), ('NMAE', 'NMAE', 3), ('NRMSE %', 'NRMSE_percent', 2), ('NMBE %', 'percent_bias', 2), ('r^2', 'Pearson_r_squared', 3), ('R^2', 'coefficient_of_determination_R_squared', 3), ('Slope', 'regression_slope', 3), ('Intercept', 'regression_intercept', 2), ('Neg. n', 'negative_hours', 0)]

def main():
    report = json.loads(project_path(ROOT, 'ambient_analysis/provenance_and_results.json').read_text(encoding='utf-8'))
    document = fitz.open()
    page = document.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
    fonts = {'helv': fitz.Font('helv'), 'hebo': fitz.Font('hebo')}
    y = 32.0

    def paragraph(text, size=8.2, bold=False, color=INK, gap=3):
        nonlocal y
        face = 'hebo' if bold else 'helv'
        lines, line = ([], '')
        for word in text.split():
            candidate = (line + ' ' + word).strip()
            if line and fonts[face].text_length(candidate, fontsize=size) > CONTENT_WIDTH:
                lines.append(line)
                line = word
            else:
                line = candidate
        if line:
            lines.append(line)
        for line in lines:
            page.insert_text((MARGIN, y), line, fontname=face, fontsize=size, color=color)
            y += size * 1.2
        y += gap

    def cell(text, x, width, baseline, size=8.2, bold=False, color=INK, left=False):
        face = 'hebo' if bold else 'helv'
        length = fonts[face].text_length(text, fontsize=size)
        assert length < width - 5, (text, length, width)
        page.insert_text((x + 5 if left else x + (width - length) / 2, baseline), text, fontname=face, fontsize=size, color=color)
    paragraph('Holder ambient calibrations applied to wildfire events', size=17, bold=True, color=ACCENT, gap=2)
    paragraph('All 8 AIRS ambient equations (Table S3) + raw baselines + Hojeily hybrid | AQA2020 Plantower | EPA 36-081-0124, POC 24 / method 736 | no fitting or training on F1/F2.', gap=3)
    paragraph('* T/RH variants use AQA2020 ambient measurements as proxies for unavailable PurpleAir internal T/RH. These six comparisons are exploratory; no measured PurpleAir series is available.', size=8.2, bold=True, color=ACCENT, gap=7)
    widths = [118, 54, 54, 54, 54, 64, 64, 50, 50, 55, 68, 51]
    assert sum(widths) == CONTENT_WIDTH
    edges = [MARGIN]
    for width in widths:
        edges.append(edges[-1] + width)
    scores = {(r['event'], r['method_id']): r for r in report['results']}
    for event, dates in [('Fire 1', 'June 6-9, 2023'), ('Fire 2', 'June 28-30, 2023')]:
        base = scores[event, 'raw_atm']
        paragraph(f"{('F1' if event == 'Fire 1' else 'F2')}: {dates}, NYC | {base['n']} paired hours | mean EPA = {base['reference_mean']:.2f} ug/m3", size=9.4, bold=True, color=ACCENT, gap=3)
        page.draw_rect(fitz.Rect(MARGIN, y - 3, PAGE_WIDTH - MARGIN, y + 14), color=None, fill=ACCENT)
        for column, title in enumerate(['Method'] + [m[0] for m in TABLE_METRICS]):
            cell(title, edges[column], widths[column], y + 8, size=8, bold=True, color=(1, 1, 1))
        y += 14
        for row_index, method in enumerate(report['methods']):
            if row_index % 2 == 0:
                page.draw_rect(fitz.Rect(MARGIN, y, PAGE_WIDTH - MARGIN, y + 15.5), color=None, fill=PALE)
            if row_index in [2, 6, 10]:
                page.draw_line((MARGIN, y), (PAGE_WIDTH - MARGIN, y), color=(0.75, 0.7, 0.79), width=0.5)
            label = method['label'] + ('*' if method['uses_ambient_proxy'] else '')
            cell(label, edges[0], widths[0], y + 10.8, left=True)
            row = scores[event, method['id']]
            for column, (_, key, decimals) in enumerate(TABLE_METRICS, start=1):
                cell(f'{row[key]:.{decimals}f}', edges[column], widths[column], y + 10.8)
            y += 15.5
        y += 11
    paragraph('Errors: e = estimate - EPA; MAE = mean(abs(e)); RMSE = sqrt(mean(e^2)); MBE = mean(e). NMAE = MAE/mean(EPA); NRMSE % = 100*RMSE/mean(EPA); NMBE % = 100*MBE/mean(EPA). MAE, RMSE, MBE and intercept are in ug/m3; positive bias means overestimation.', size=7.8)
    paragraph('r^2 = corr(estimate, EPA)^2; R^2 = 1 - SSE/SST using estimate - EPA errors. Slope b and intercept a describe diagnostic OLS: estimate = a + b*EPA; ideal b = 1, a = 0. They do not replace the published correction coefficients.', size=7.8)
    paragraph("Neg. n = count of estimates below zero; all are retained. The same hours and EPA fire qualifiers are retained for every method. Evaluation data remain smoke-impacted; 'ambient' describes the calibration source. AIRS reference range: 0.5-102.6 ug/m3; extrapolation is uncertain.", size=7.8, color=GRAY)
    citations = [('Holder equations: doi.org/10.3390/s20174796 (supplement Table S3) | Sensor data: zenodo.org/records/16989885 | Reference: EPA AirData hourly archives', 'https://doi.org/10.3390/s20174796'), ('ambient_analysis/: full errors, equations, hourly data, smoke-versus-ambient comparison and validation. Reproduce: python analyze_ambient_calibrations.py.', None)]
    for text, url in citations:
        line_y = y
        paragraph(text, size=7.3, color=GRAY, gap=0)
        if url:
            page.insert_link({'kind': fitz.LINK_URI, 'from': fitz.Rect(MARGIN, line_y - 8, PAGE_WIDTH - MARGIN, line_y + 2), 'uri': url})
    assert y < PAGE_HEIGHT - 20, f'Report overflow: {y}'
    path = project_path(ROOT, 'PurpleAir_ambient_calibrations_F1_F2_one_page.pdf')
    document.set_metadata({'title': 'Holder ambient calibrations applied to wildfire events F1 and F2', 'author': 'Guided Study', 'subject': 'AIRS ambient Table S3 coefficients; smoke-impacted F1/F2 evaluation; ambient meteorology proxies'})
    document.save(path, garbage=4, deflate=True)
    document.close()
    with fitz.open(path) as pdf:
        assert pdf.page_count == 1
        pdf[0].get_pixmap(matrix=fitz.Matrix(1.7, 1.7), alpha=False).save(project_path(ROOT, 'ambient_analysis/report_preview.png'))
    print(f'Saved one-page landscape report: {path}; content bottom {y:.1f} pt')
if __name__ == '__main__':
    main()
