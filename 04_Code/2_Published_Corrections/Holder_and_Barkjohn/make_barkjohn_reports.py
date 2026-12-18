"""Render new ambient and smoke comparison copies containing Barkjohn rows."""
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

def render(report, family):
    table = report['families'][family]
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
    title = 'Holder ambient calibrations + Barkjohn' if family == 'ambient' else 'Holder smoke calibrations + Barkjohn'
    paragraph(title + ' | F1 and F2', size=17, bold=True, color=ACCENT, gap=2)
    paragraph('8 Holder variants + Barkjohn 2021/2022 + raw baselines + Hojeily hybrid | AQA2020 Plantower | EPA 36-081-0124, POC 24 / method 736 | no fitting or training on F1/F2.', gap=3)
    paragraph('* T/RH terms use AQA2020 ambient measurements as proxies for unavailable PurpleAir internal T/RH. All Barkjohn applications and Holder T/RH variants are exploratory transfers.', size=8.2, bold=True, color=ACCENT, gap=7)
    widths = [118, 54, 54, 54, 54, 64, 64, 50, 50, 55, 68, 51]
    assert sum(widths) == CONTENT_WIDTH
    edges = [MARGIN]
    for width in widths:
        edges.append(edges[-1] + width)
    scores = {(r['event'], r['method_id']): r for r in table['results']}
    for event, dates in [('Fire 1', 'June 6-9, 2023'), ('Fire 2', 'June 28-30, 2023')]:
        base = scores[event, 'raw_atm']
        paragraph(f"{('F1' if event == 'Fire 1' else 'F2')}: {dates}, NYC | {base['n']} paired hours | mean EPA = {base['reference_mean']:.2f} ug/m3", size=9.4, bold=True, color=ACCENT, gap=3)
        page.draw_rect(fitz.Rect(MARGIN, y - 3, PAGE_WIDTH - MARGIN, y + 14), color=None, fill=ACCENT)
        for column, title in enumerate(['Method'] + [m[0] for m in TABLE_METRICS]):
            cell(title, edges[column], widths[column], y + 8, size=8, bold=True, color=(1, 1, 1))
        y += 14
        for row_index, method in enumerate(table['methods']):
            if method['id'].startswith('barkjohn_'):
                page.draw_rect(fitz.Rect(MARGIN, y, PAGE_WIDTH - MARGIN, y + 13.2), color=None, fill=(0.88, 0.95, 0.92))
            elif row_index % 2 == 0:
                page.draw_rect(fitz.Rect(MARGIN, y, PAGE_WIDTH - MARGIN, y + 13.2), color=None, fill=PALE)
            if row_index in [2, 6, 10, 12]:
                page.draw_line((MARGIN, y), (PAGE_WIDTH - MARGIN, y), color=(0.75, 0.7, 0.79), width=0.5)
            label = method['label'] + ('*' if method['uses_ambient_proxy'] else '')
            cell(label, edges[0], widths[0], y + 9.3, size=8, left=True)
            row = scores[event, method['id']]
            for column, (_, key, decimals) in enumerate(TABLE_METRICS, start=1):
                cell(f'{row[key]:.{decimals}f}', edges[column], widths[column], y + 9.3, size=8)
            y += 13.2
        y += 8
    paragraph('Errors: e = estimate - EPA; MAE = mean(abs(e)); RMSE = sqrt(mean(e^2)); MBE = mean(e). NMAE = MAE/mean(EPA); NRMSE % = 100*RMSE/mean(EPA); NMBE % = 100*MBE/mean(EPA). MAE, RMSE, MBE and intercept are in ug/m3; positive bias means overestimation.', size=7.8)
    paragraph('r^2 = corr(estimate, EPA)^2; R^2 = 1 - SSE/SST using estimate - EPA errors. Slope b and intercept a describe diagnostic OLS: estimate = a + b*EPA; ideal b = 1, a = 0. They do not replace the published correction coefficients.', size=7.8)
    paragraph('Barkjohn 2021: L = 0.524*CF1 - 0.0862*RH + 5.75. Barkjohn 2022 extends L at CF1 >= 570. F1 has 1 transition hour; F2 has none, so both Barkjohn rows match in F2. Neg. n counts negative estimates, which are retained. All evaluation hours remain smoke-impacted.', size=7.8, color=GRAY)
    citations = [('Sources: Barkjohn 2021 doi:10.5194/amt-14-4617-2021 | Barkjohn 2022 doi:10.3390/s22249669 | Holder 2020 doi:10.3390/s20174796', 'https://doi.org/10.3390/s22249669'), ('barkjohn_analysis/: full errors, equations, hourly data and validation. Reproduce: python analyze_barkjohn.py. Existing Holder-only reports are unchanged.', None)]
    for text, url in citations:
        line_y = y
        paragraph(text, size=7.3, color=GRAY, gap=0)
        if url:
            page.insert_link({'kind': fitz.LINK_URI, 'from': fitz.Rect(MARGIN, line_y - 8, PAGE_WIDTH - MARGIN, line_y + 2), 'uri': url})
    assert y < PAGE_HEIGHT - 20, f'Report overflow: {y}'
    name = 'PurpleAir_ambient_calibrations_F1_F2_with_Barkjohn_one_page.pdf' if family == 'ambient' else 'PurpleAir_atmospheric_wildfire_with_Barkjohn_one_page.pdf'
    path = project_path(ROOT, name)
    document.set_metadata({'title': title + ': full error metrics for F1 and F2', 'author': 'Guided Study', 'subject': 'F1 and F2 NYC dates; published coefficients; diagnostic regressions; ambient meteorology proxies'})
    document.save(path, garbage=4, deflate=True)
    document.close()
    with fitz.open(path) as pdf:
        assert pdf.page_count == 1
        pdf[0].get_pixmap(matrix=fitz.Matrix(1.7, 1.7), alpha=False).save(project_path(ROOT, f'barkjohn_analysis/{family}_report_preview.png'))
    print(f'Saved one-page landscape report: {path}; content bottom {y:.1f} pt')

def main():
    report = json.loads(project_path(ROOT, 'barkjohn_analysis/provenance_and_results.json').read_text(encoding='utf-8'))
    for family in ['ambient', 'smoke']:
        render(report, family)
if __name__ == '__main__':
    main()
