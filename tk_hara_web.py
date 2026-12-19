"""Local-only browser UI for TK-HARA; Python standard library."""
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import parse_qs
from html import escape
import json
from tk_hara import GROUPS

CSS='''body{font:16px system-ui,sans-serif;background:#f4f7f8;color:#19313c;margin:0}main{max-width:1100px;margin:auto;padding:32px}h1{font-size:30px;margin-bottom:4px}h2{font-size:19px;margin-top:24px}p,li{line-height:1.6}section{background:white;padding:20px;border:1px solid #d9e2e5;border-radius:12px;margin:16px 0}label{display:block;margin:12px 0 5px;font-weight:600}input,select,textarea{box-sizing:border-box;width:100%;padding:10px;border:1px solid #9aafb7;border-radius:6px;font:inherit}button{background:#155e63;color:white;padding:11px 20px;border:0;border-radius:6px;cursor:pointer;font:inherit;margin:12px 8px 0 0}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px}.tile{background:#eff5f5;padding:14px;border-radius:8px}.tile strong{font-size:23px;display:block;overflow-wrap:anywhere}small{color:#4a626d}table{width:100%;border-collapse:collapse;font-size:14px}td,th{padding:8px;text-align:left;border-bottom:1px solid #dbe4e7;overflow-wrap:anywhere}th{background:#eef4f5}.scroll{overflow-x:auto}.warn{border-left:4px solid #b46c1d;padding:9px 13px;background:#fff5e7}code{overflow-wrap:anywhere}@media print{body{background:white}main{padding:0}form,button,.noprint{display:none}section{break-inside:avoid;border:0;padding:5px}td,th{font-size:11px}}'''
def esc(v):return escape(str(v),quote=True)
def num(v):return '—' if v is None else f'{v:.4g}'
def page(values=None,result=None,error=None):
    v=values or {};get=lambda k:esc(v.get(k,''));opts='<option value="">미지정 / 구조 일치 시 자동 확인</option>'+''.join(f'<option {"selected" if v.get("moa")==k else ""}>{esc(k)}</option>' for k in sorted(GROUPS));out=''
    if error:out=f'<section class="warn" role="alert">{esc(error)}</section>'
    if result:
        a=result;tiles=[('대표 EC50 (mg/L)',num(a['point_ec50'])),('q-RASAR-Exact (mg/L)',num(a['qexact_ec50'])),('내부 오차 기반 근사 범위',' ~ '.join(map(num,a['approx_interval_mg_L']))),('잠재적 고독성 선별','우선 검토' if a['priority'] else '선별 기준 미충족'),('실험정보 통합 (mg/L)',num(a['standard_ec50'])),('실험 가중치 감소 (mg/L)',num(a['sensitivity_ec50']))]
        cells=''.join(f'<div class="tile"><small>{esc(k)}</small><strong>{esc(w)}</strong></div>' for k,w in tiles)
        refs=''.join(f'<tr><td>{esc(r["name"])}</td><td>{esc(r["cas"])}</td><td>{num(r["similarity"])}</td><td>{esc(r["reported_ec50"])}</td><td>{esc(r["moa"])}</td><td>{"선정" if r["selected"] else "참고"}</td><td>{num(r["weight"])}</td></tr>' for r in a['references'])
        experts=''.join(f'<tr><td>{esc(k)}</td><td>{num(w["ec50"])}</td><td>{num(w["weight"])}</td></tr>' for k,w in a['experts'].items())
        js=json.dumps(a,ensure_ascii=False).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
        out=f'''<section><h2>평가 결과 · {esc(a['name'] or a['canonical_smiles'])}</h2><p>CAS {esc(a['cas'] or '미입력')} · 물벼룩 48시간 EC50</p><div class="grid">{cells}</div><p class="warn">연구용 스크리닝 결과. 법적 유해성 분류 또는 실험자료 대체에 사용하지 마세요. 근사 범위는 외부 보정되지 않았습니다.</p><p><b>기존 입력:</b> {esc(a['input_report'] or '없음')} mg/L · <b>등록 자료:</b> {esc(a['stored_report'] or '없음')} mg/L</p><p><b>불일치 점수:</b> {num(a['conflict_score'])} (실험 오류 확률 아님) · <b>구조 근거를 충족한 재검토 플래그:</b> {'해당' if a['review_flag'] else '미해당'}</p><p>보수적 선별 기준 {num(a['screen_cut_mg_L'])} mg/L는 연구용 점수 기준이며 법적 고독성 분류 기준이 아닙니다. 기존 고독성 보고는 우선 검토 대상으로 유지합니다.</p><h2>독성학적 근거 및 적용범위</h2><p>작용기전: {esc(a['moa'])} ({esc(a['moa_source'])}) · 구조군: {esc(a['pfas_family'])}<br>모티프: {esc(', '.join(a['motifs']) or '미확인')} · 분자량: {num(a['molecular_weight'])} · 계산 logP: {num(a['computed_logP'])}<br>최대 유사도: {num(a['top_similarity'])} · 유효 참조 수: {num(a['effective_n'])} · Adaptive RA EC50: {num(a['adaptive_ec50'])}</p><p class="warn">{esc(a['domain_note'])}</p><p>학습자료 {a['training_n']}종 · 제외된 동일 연결구조: {esc(', '.join(a['excluded_reference_ids']) or '없음')}</p><h2>참조물질</h2><div class="scroll"><table><thead><tr><th>물질</th><th>CAS</th><th>유사도</th><th>보고 EC50 (mg/L)</th><th>MoA</th><th>참조 선정</th><th>가중치</th></tr></thead><tbody>{refs}</tbody></table></div><h2>정량 모델의 기여</h2><table><thead><tr><th>모델</th><th>EC50 (mg/L)</th><th>결합 가중치</th></tr></thead><tbody>{experts}</tbody></table><p><small>모델 {esc(a['version'])} · 학습자료 SHA256 <code>{esc(a['training_sha256'])}</code></small></p><script type="application/json" id="report">{js}</script><button onclick="window.print()">평가보고서 인쇄 / PDF 저장</button><button onclick="const b=new Blob([document.getElementById('report').textContent],{{type:'application/json'}});const u=URL.createObjectURL(b);const a=document.createElement('a');a.href=u;a.download='TK-HARA-report.json';a.click();URL.revokeObjectURL(u)">JSON 내려받기</button></section>'''
    return f'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>TK-HARA v1.0</title><style>{CSS}</style></head><body><main><header><h1>TK-HARA v1.0</h1><p>PFAS 물벼룩 급성독성 평가 · 로컬 연구용 프로그램</p></header><section><form method="post"><label>SMILES (필수)</label><textarea name="smiles" rows="3" required>{get('smiles')}</textarea><div class="grid"><div><label>물질명 (선택)</label><input name="name" value="{get('name')}"></div><div><label>CAS (선택)</label><input name="cas" value="{get('cas')}"></div></div><label>기존 48시간 EC50 (mg/L, 선택)</label><input name="report" value="{get('report')}" placeholder="예: 10 또는 &gt;100"><label>독성 작용기전 (선택)</label><select name="moa">{opts}</select><label>수동 작용기전 지정 출처 (지정 시 필수)</label><input name="moa_source" value="{get('moa_source')}"><button type="submit">독성 평가 실행</button></form><small>현재 정확한 수치와 우측 중도절단(&gt;)만 지원합니다. 이름/CAS는 표시용이며 SMILES와의 일치는 자동 확인하지 않습니다.</small></section>{out}<p class="noprint"><small>데이터는 로컬에서 처리됩니다. 별도의 외부 API 호출 없음.</small></p></main></body></html>'''

def serve(engine,port=8765):
    class Handler(BaseHTTPRequestHandler):
        def send_page(self,body,status=200):
            b=body.encode('utf-8');self.send_response(status);self.send_header('Content-Type','text/html; charset=utf-8');self.send_header('Content-Length',str(len(b)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(b)
        def do_GET(self):
            if self.path!='/':self.send_error(404);return
            self.send_page(page())
        def do_POST(self):
            if self.path!='/':self.send_error(404);return
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<=20000:raise ValueError('Invalid request size')
                v={k:a[0] for k,a in parse_qs(self.rfile.read(n).decode('utf-8'),keep_blank_values=True).items()};keys=['smiles','report','name','cas','moa','moa_source'];a=engine.assess(**{k:v.get(k,'') for k in keys});self.send_page(page(v,a))
            except ValueError as e:self.send_page(page(locals().get('v',{}),error=str(e)),400)
    print(f'Local UI: http://127.0.0.1:{port}',flush=True);HTTPServer(('127.0.0.1',port),Handler).serve_forever()
