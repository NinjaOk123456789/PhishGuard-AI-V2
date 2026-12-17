import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import ast
import numpy as np
import torch, joblib, time
from pathlib import Path
from model import Net, normalize, features, encode
st.set_page_config(page_title='PhishGuard AI',page_icon='🛡️',layout='wide')
ROOT=Path(__file__).parent
MODELS=['RF','XGB','MLP','CNN','BiLSTM','Attention']
st.markdown('''<style>.stApp{background:#091422;color:#e5edf8}.hero{padding:28px;border:1px solid #28485c;border-radius:18px;background:linear-gradient(120deg,#112b40,#101c30);margin-bottom:24px}.hero h1{color:#67e8f9;margin:0}.hero p{color:#a9bfd3}.stButton button{background:#087e8b;color:white;border:0;border-radius:9px} [data-testid="stMetric"]{background:#122438;border:1px solid #29465b;padding:16px;border-radius:12px}</style><div class="hero"><small>CYBERSECURITY / ADVANCED AI / V2</small><h1>🛡 PhishGuard AI</h1><p>Phát hiện đường dẫn lừa đảo · Phân tích URL ngoại tuyến · So sánh mô hình</p></div>''',unsafe_allow_html=True)
@st.cache_resource
def load(kind,norm,seed):
    p=ROOT/'models'/f'{seed}_domain_{norm}'/kind
    if kind=='RF': return joblib.load(p/'model_compressed.joblib'),None
    if kind == 'XGB':
        from xgboost import XGBClassifier
        model = XGBClassifier()
        model.load_model(p / 'model.ubj')
        model.set_params(n_jobs=1)
        return model, None
    model=Net(kind,len(features('example.org'))); model.load_state_dict(torch.load(p/'best.pt',map_location='cpu',weights_only=True)); model.eval()
    return model,np.load(p/'scaler.npz') if kind=='MLP' else None

def predict(urls,kind,norm,seed):
    model,scaler=load(kind,norm,seed)
    u=[normalize(x if '://' in x else 'http://'+x) for x in urls] if norm else urls
    t=time.perf_counter()
    if kind in ['RF','XGB','MLP']:
        x=np.array([features(v) for v in u],dtype=np.float32)
        if kind!='MLP': scores=model.predict_proba(x)[:,list(model.classes_).index(1)]
        else:
            x=((x-scaler['mean'])/scaler['std']).astype(np.float32)
            with torch.inference_mode(): scores=model(torch.from_numpy(x)).sigmoid().numpy()
    else:
        with torch.inference_mode(): scores=model(torch.from_numpy(encode(u))).sigmoid().numpy()
    return np.asarray(scores).reshape(-1),(time.perf_counter()-t)*1000

def has_weights(kind,norm,seed):
    p=ROOT/'models'/f'{seed}_domain_{norm}'/kind
    if kind=='RF': return (p/'model_compressed.joblib').exists()
    return (p/'model.ubj').exists() if kind=='XGB' else (p/'best.pt').exists()

st.sidebar.title('Cấu hình phân tích')
AVAILABLE_SEEDS=[s for s in [42,123,2026] if any(has_weights(m,n,s) for m in MODELS for n in [False,True])] or [42]
seed=st.sidebar.selectbox('Seed',AVAILABLE_SEEDS); norm=st.sidebar.radio('Biểu diễn URL',['Raw','Normalized'])=='Normalized'
AVAILABLE_MODELS=[m for m in MODELS if has_weights(m,norm,seed)]
selected=st.sidebar.multiselect('Mô hình',AVAILABLE_MODELS,default=[m for m in ['BiLSTM','Attention'] if m in AVAILABLE_MODELS])
st.sidebar.caption('Domain-disjoint · CPU inference · Ngưỡng 0,5')
a,b,c,dtab=st.tabs(['Kiểm tra URL','Kiểm tra hàng loạt','Kết quả nghiên cứu','Tổng quan toàn bộ'])
def analyze(urls):
    rows=[]
    for kind in selected:
        try:
            scores,ms=predict(urls,kind,norm,seed)
            rows.extend(dict(URL=u,model=kind,score=float(s),prediction='Không hợp lệ' if s>=.5 else 'Hợp lệ',ms_per_url=ms/len(urls)) for u,s in zip(urls,scores))
        except Exception as e: st.warning(f'{kind}: không thể suy luận — {e}')
    return pd.DataFrame(rows)
def display_results(r):
    table=r.copy()
    table['score']=(table['score']*100).round(2)
    table['ms_per_url']=table['ms_per_url'].round(2)
    return table.rename(columns={'model':'Mô hình','score':'Điểm nghi ngờ lừa đảo (%)','prediction':'Kết quả phân loại','ms_per_url':'Thời gian (ms/URL)'})

with a:
    st.subheader('Phân tích đường dẫn')
    url=st.text_input('URL cần kiểm tra',placeholder='https://example.org/')
    if st.button('Phân tích URL',type='primary'):
        if not url.strip() or not selected: st.warning('Nhập URL và chọn mô hình.')
        else:
            r=analyze([url.strip()])
            if not r.empty:
                st.markdown('#### Điểm nghi ngờ lừa đảo (%)')
                for col,(_,row) in zip(st.columns(len(r)),r.iterrows()):
                    color = '#4ade80' if row.score < .5 else '#f87171'
                    symbol = '✓' if row.score < .5 else '✕'
                    col.markdown(f'<div style="background:#122438;border:1px solid #29465b;padding:16px;border-radius:12px"><div style="color:#a9bfd3">{row.model}</div><div style="font-size:26px;font-weight:700;color:{color}">{row.score:.2%}</div><div style="color:{color};font-weight:600">{symbol} {row.prediction}</div></div>',unsafe_allow_html=True)
                chart=r.assign(percent=r.score*100)
                fig=px.bar(chart,x='model',y='percent',color='prediction',text=chart.percent.map(lambda v:f'{v:.2f}%'),color_discrete_map={'Hợp lệ':'#4ade80','Không hợp lệ':'#f87171'},labels={'model':'Mô hình','percent':'Điểm nghi ngờ lừa đảo (%)','prediction':'Kết quả phân loại'})
                fig.update_traces(textposition='auto',hovertemplate='%{x}: %{y:.2f}%<extra></extra>')
                fig.update_yaxes(range=[0,100],ticksuffix='%',dtick=25,fixedrange=True)
                fig.add_hline(y=50,line_dash='dash',line_color='#f87171',annotation_text='Ngưỡng phân loại 50%',annotation_position='top right')
                fig.update_layout(template='plotly_dark',paper_bgcolor='#091422',plot_bgcolor='#101e30',font_color='#e5edf8',legend_title_text='',height=390)
                st.plotly_chart(fig,use_container_width=True)
                st.dataframe(display_results(r),hide_index=True,use_container_width=True)
    st.caption('Điểm đầu ra chưa hiệu chỉnh xác suất; không phải xác nhận website an toàn. Hệ thống không mở URL.')
with b:
    st.subheader('Phân tích danh sách URL')
    f=st.file_uploader('CSV có cột URL',type='csv')
    if f and st.button('Chạy phân tích CSV'):
        try:
            d=pd.read_csv(f)
            d.columns = d.columns.str.strip().str.upper()

            if 'URL' not in d.columns:
                st.error('File CSV phải có cột URL.')
            else:
                urls = d['URL'].dropna().astype(str).str.strip()
                urls = urls[urls != ''].tolist()[:1000]

                if urls and selected:
                    r = analyze(urls)
                    if not r.empty:
                        table = display_results(r)
                        st.dataframe(
                            table,
                            hide_index=True,
                            use_container_width=True
                        )
                        st.download_button(
                            'Tải kết quả CSV',
                            table.to_csv(index=False).encode('utf-8-sig'),
                            'predictions.csv',
                            mime='text/csv'
                        )
                else:
                    st.warning('Không có URL hoặc mô hình.')

        except Exception as e:
            st.error(str(e))

    st.caption('Tối đa 1.000 URL mỗi lần. Nhãn phân loại là dự đoán của AI, không đảm bảo website an toàn.')
# Dashboard: independent filters, grouped bars, actual experimental results.
def dashboard():
    st.subheader('Kết quả thực nghiệm V2')
    path = ROOT / 'results.csv'
    if not path.exists():
        st.warning('Không tìm thấy results.csv.')
        return
    d = pd.read_csv(path)
    d['Biểu diễn'] = d['normalized'].astype(str).str.lower().map({'true':'Normalized URL','false':'Raw URL','1':'Normalized URL','0':'Raw URL'})
    x,y,z = st.columns(3)
    x.metric('Lượt huấn luyện',len(d.drop_duplicates(['seed','split','normalized','model'])))
    y.metric('Lượt đánh giá',len(d)); z.metric('Mô hình',d.model.nunique())
    metrics = {'Macro-F1':'macro_f1','Accuracy':'accuracy','Precision – phishing':'precision_1','Recall – phishing':'recall_1','F1 – phishing':'f1_1','Average Precision (AP)':'pr_auc','Precision – hợp lệ':'precision_0','Recall – hợp lệ':'recall_0'}
    a1,a2,a3 = st.columns(3)
    test = a1.selectbox('Tập kiểm thử',['external','internal'],format_func=lambda v: {'external':'External Test','internal':'Internal Test'}[v])
    split = a2.selectbox('Phân chia dữ liệu',['domain','random'],format_func=lambda v: {'domain':'Domain-disjoint','random':'Random Split'}[v])
    metric = a3.selectbox('Chỉ số đánh giá',list(metrics))
    q = d[(d.test==test)&(d.split==split)].copy()
    if q.empty:
        st.info('Không có kết quả cho cấu hình này.'); return
    colors = {'Raw URL':'#22d3ee','Normalized URL':'#818cf8'}
    order = {'model':MODELS,'Biểu diễn':list(colors)}
    def show(fig, height=420):
        fig.update_layout(template='plotly_dark',paper_bgcolor='#091422',plot_bgcolor='#101e30',font_color='#e5edf8',height=height,margin=dict(l=20,r=20,t=35,b=35),legend_title_text='',legend=dict(orientation='h',y=1.08))
        st.plotly_chart(fig,use_container_width=True)
    s = q.groupby(['model','Biểu diễn'])[metrics[metric]].agg(mean='mean',std='std',seeds='count').reset_index()
    s['mean'] *= 100; s['std'] *= 100
    s['std'] = s['std'].fillna(0)
    s['label'] = s['mean'].map(lambda v:f'{v:.2f}%')
    st.markdown('#### So sánh hiệu năng')
    fig = px.bar(s,x='model',y='mean',color='Biểu diễn',barmode='group',error_y='std',text='label',color_discrete_map=colors,category_orders=order,labels={'model':'Mô hình','mean':metric+' (%)'})
    fig.update_traces(textposition='outside',cliponaxis=False)
    fig.update_yaxes(range=[0,108],ticksuffix='%')
    show(fig)
    st.caption('Trung bình ± độ lệch chuẩn qua các seed; trục giá trị 0–100%, phần dư phía trên dành cho nhãn và thanh sai số. AP là Average Precision, không phải tích phân PR-AUC hình thang.')
    st.markdown('#### Xếp hạng theo cấu hình URL')
    rep = st.radio('Biểu diễn dùng để xếp hạng',list(colors),horizontal=True,key='rank_rep')
    ranking = s[s['Biểu diễn']==rep].sort_values('mean',ascending=False).reset_index(drop=True)
    ranking.insert(0,'Hạng',range(1,len(ranking)+1))
    st.dataframe(ranking[['Hạng','model','mean','std','seeds']].rename(columns={'model':'Mô hình','mean':'Trung bình (%)','std':'Độ lệch chuẩn (điểm %)','seeds':'Số lượt'}).round(3),hide_index=True,use_container_width=True)
    st.markdown('#### Ma trận nhầm lẫn và phân tích lỗi')
    if 'confusion' in q:
        def matrix(v):
            a=np.asarray(ast.literal_eval(str(v)),dtype=int)
            if a.shape!=(2,2): raise ValueError('Confusion matrix must be 2×2')
            return a
        try:
            q['cm']=q.confusion.map(matrix)
            q['FP']=q.cm.map(lambda a:a[0,1]); q['FN']=q.cm.map(lambda a:a[1,0])
            q['FPR']=q.cm.map(lambda a:100*a[0,1]/max(1,a[0].sum()))
            q['FNR']=q.cm.map(lambda a:100*a[1,0]/max(1,a[1].sum()))
            k1,k2,k3=st.columns(3)
            model=k1.selectbox('Mô hình ma trận',MODELS,key='cm_model')
            representation=k2.selectbox('Biểu diễn ma trận',list(colors),key='cm_rep')
            sd=k3.selectbox('Seed ma trận',sorted(q.seed.unique()),key='cm_seed')
            r=q[(q.model==model)&(q['Biểu diễn']==representation)&(q.seed==sd)]
            if not r.empty:
                cm=r.iloc[0].cm
                fig=go.Figure(go.Heatmap(z=cm,x=['Hợp lệ','Lừa đảo'],y=['Hợp lệ','Lừa đảo'],colorscale='Teal',text=cm,texttemplate='%{text:,}',hovertemplate='Thực tế: %{y}<br>Dự đoán: %{x}<br>Số URL: %{z:,}<extra></extra>'))
                fig.update_xaxes(title='Dự đoán'); fig.update_yaxes(title='Nhãn thực tế',autorange='reversed')
                show(fig,350)
                m1,m2,m3,m4=st.columns(4)
                for col,label,value in zip([m1,m2,m3,m4],['TN – đúng hợp lệ','FP – báo động nhầm','FN – bỏ sót','TP – đúng lừa đảo'],cm.ravel()): col.metric(label,f'{value:,}')
            e=q.groupby(['model','Biểu diễn'])[['FPR','FNR']].mean().reset_index()
            error=st.radio('Tỷ lệ lỗi trung bình',['FPR','FNR'],horizontal=True,format_func=lambda v:{'FPR':'FP / tổng URL hợp lệ','FNR':'FN / tổng URL lừa đảo'}[v])
            fig=px.bar(e,x='model',y=error,color='Biểu diễn',barmode='group',color_discrete_map=colors,category_orders=order,labels={error:'Tỷ lệ lỗi (%)','model':'Mô hình'})
            show(fig)
            st.caption('Tỷ lệ lỗi trung bình theo seed; không cộng các lượt đánh giá lặp trên cùng External Test.')
        except (ValueError,SyntaxError,TypeError) as exc:
            st.warning(f'Không đọc được ma trận nhầm lẫn: {exc}')
    st.markdown('#### Chi phí tính toán')
    costs={'Thời gian huấn luyện (phút)':'fit_minutes','Thời gian suy luận (ms/URL)':'ms_per_url','Kích thước mô hình (MiB)':'model_mb'}
    cost=st.selectbox('Chỉ số chi phí',list(costs))
    col=costs[cost]
    if col in q:
        device_col='training_device' if col=='fit_minutes' else 'device'
        cc=q.copy()
        if col!='model_mb' and device_col in cc:
            devices=sorted(cc[device_col].dropna().unique())
            chosen=st.selectbox('Thiết bị ghi nhận',devices,key='cost_device_'+col)
            cc=cc[cc[device_col]==chosen]
        if not cc.empty:
            cs=cc.groupby(['model','Biểu diễn'])[col].mean().reset_index()
            fig=px.bar(cs,x='model',y=col,color='Biểu diễn',barmode='group',color_discrete_map=colors,category_orders=order,labels={col:cost,'model':'Mô hình'})
            show(fig)
        st.caption('Thời gian chỉ mang tính mô tả; CPU/GPU, phần cứng và phiên chạy khác nhau không tạo thành benchmark tốc độ công bằng.')
    with st.expander('Dữ liệu thực nghiệm chi tiết'):
        st.dataframe(q.drop(columns=['cm'],errors='ignore'),hide_index=True,use_container_width=True)
        st.download_button('Tải bảng kết quả đã lọc',q.drop(columns=['cm'],errors='ignore').to_csv(index=False).encode('utf-8-sig'),'research_filtered.csv',mime='text/csv')

with c:
    dashboard()


def overview():
    st.subheader('Tổng quan toàn bộ kết quả thực nghiệm')
    path=ROOT/'results.csv'
    if not path.exists():
        st.warning('Không tìm thấy results.csv.')
        return
    data=pd.read_csv(path)
    data['Biểu diễn']=data.normalized.astype(str).str.lower().map({'true':'Normalized URL','false':'Raw URL','1':'Normalized URL','0':'Raw URL'})
    x,y,z=st.columns(3)
    x.metric('Lượt huấn luyện',len(data.drop_duplicates(['seed','split','normalized','model'])))
    y.metric('Lượt đánh giá',len(data))
    z.metric('Mô hình',data.model.nunique())
    t1,t2,t3,t4=st.columns(4)
    test=t1.selectbox('Tập kiểm thử',['external','internal'],key='all_test')
    split=t2.selectbox('Phân chia',['domain','random'],key='all_split')
    q=data[(data.test==test)&(data.split==split)].copy()
    if q.empty:
        st.info('Không có dữ liệu.')
        return
    sd=t3.selectbox('Seed ma trận',sorted(q.seed.unique()),key='all_seed')
    rep=t4.selectbox('Biểu diễn ma trận',['Raw URL','Normalized URL','Cả hai'],key='all_rep')
    colors={'Raw URL':'#22d3ee','Normalized URL':'#818cf8'}
    order={'model':MODELS,'Biểu diễn':list(colors)}
    charts=[]
    def render(fig,key,height=330):
        fig.update_layout(template='plotly_dark',paper_bgcolor='#091422',plot_bgcolor='#101e30',font_color='#e5edf8',height=height,margin=dict(l=35,r=20,t=65,b=40),legend_title_text='',legend=dict(orientation='h',y=1.12))
        charts.append(fig)
        st.plotly_chart(fig,use_container_width=True,key=key)
    def bars(frame,col,title,key,percent=False,sdcol=None):
        fig=px.bar(frame,x='model',y=col,color='Biểu diễn',barmode='group',error_y=sdcol,color_discrete_map=colors,category_orders=order,title=title,labels={'model':'Mô hình',col:title},text_auto='.2f' if percent else '.3g')
        if percent:
            fig.update_yaxes(range=[0,108],ticksuffix='%')
        fig.update_traces(textposition='outside',cliponaxis=False)
        render(fig,key)
    metrics={'Macro-F1':'macro_f1','Accuracy':'accuracy','Precision – phishing':'precision_1','Recall – phishing':'recall_1','F1 – phishing':'f1_1','Average Precision (AP)':'pr_auc','Precision – hợp lệ':'precision_0','Recall – hợp lệ':'recall_0'}
    st.markdown('### Tất cả chỉ số đánh giá')
    for i,(label,col) in enumerate(metrics.items()):
        if col not in q: continue
        if i%2==0: cols=st.columns(2)
        with cols[i%2]:
            g=q.groupby(['model','Biểu diễn'])[col].agg(mean='mean',std='std').reset_index()
            g['mean']*=100
            g['std']=g['std'].fillna(0)*100
            bars(g,'mean',label,'all_metric_'+col,True,'std')
    st.caption('Trung bình ± độ lệch chuẩn theo seed. AP là Average Precision.')
    st.markdown('### Bảng tổng hợp và xếp hạng Macro-F1')
    available=[v for v in metrics.values() if v in q]
    summary=q.groupby(['model','Biểu diễn'])[available].mean().mul(100).reset_index()
    st.dataframe(summary.rename(columns={'model':'Mô hình',**{v:k+' (%)' for k,v in metrics.items()}}).round(3),hide_index=True,use_container_width=True)
    if 'macro_f1' in q:
        for representation,colbox in zip(colors,st.columns(2)):
            with colbox:
                st.markdown('**'+representation+'**')
                rank=q[q['Biểu diễn']==representation].groupby('model').macro_f1.agg(['mean','std','count']).sort_values('mean',ascending=False)
                rank[['mean','std']]*=100
                st.dataframe(rank.rename(columns={'mean':'Macro-F1 (%)','std':'SD (điểm %)','count':'Số lượt'}).round(3),use_container_width=True)
    st.markdown('### Ma trận nhầm lẫn')
    if 'confusion' in q:
        def parse(v):
            try:
                a=np.asarray(ast.literal_eval(str(v)),dtype=int)
                return a if a.shape==(2,2) and (a>=0).all() else None
            except (ValueError,SyntaxError,TypeError):
                return None
        q['cm']=q.confusion.map(parse)
        valid=q[q.cm.map(lambda a:a is not None)].copy()
        for representation in (list(colors) if rep=='Cả hai' else [rep]):
            st.markdown('**'+representation+' · Seed '+str(sd)+'**')
            subset=valid[(valid.seed==sd)&(valid['Biểu diễn']==representation)]
            vmax=max((a.max() for a in subset.cm),default=1)
            for i,m in enumerate(MODELS):
                if i%3==0: cols=st.columns(3)
                with cols[i%3]:
                    r=subset[subset.model==m]
                    if r.empty:
                        st.info(m+': không có dữ liệu')
                        continue
                    cm=r.iloc[0].cm
                    fig=go.Figure(go.Heatmap(z=cm,x=['Hợp lệ','Lừa đảo'],y=['Hợp lệ','Lừa đảo'],colorscale='Teal',zmin=0,zmax=vmax,showscale=False,text=cm,texttemplate='%{text:,}'))
                    fig.update_layout(title=m)
                    fig.update_xaxes(title='Dự đoán')
                    fig.update_yaxes(title='Thực tế',autorange='reversed')
                    render(fig,'all_cm_'+representation+m,280)
        st.markdown('### Tỷ lệ lỗi trung bình')
        if not valid.empty:
            valid['FPR']=valid.cm.map(lambda a:100*a[0,1]/a[0].sum() if a[0].sum() else np.nan)
            valid['FNR']=valid.cm.map(lambda a:100*a[1,0]/a[1].sum() if a[1].sum() else np.nan)
            e=valid.groupby(['model','Biểu diễn'])[['FPR','FNR']].mean().reset_index()
            for col,label,box in zip(['FPR','FNR'],['FPR – Báo động nhầm (%)','FNR – Bỏ sót (%)'],st.columns(2)):
                with box: bars(e,col,label,'all_'+col)
        st.caption('Tỷ lệ lỗi trung bình theo seed, không cộng các tập kiểm thử lặp.')
    st.markdown('### Chi phí tính toán')
    for col,label,device_col in [('fit_minutes','Thời gian huấn luyện (phút)','training_device'),('ms_per_url','Thời gian suy luận (ms/URL)','device'),('model_mb','Kích thước mô hình gốc (MiB)',None)]:
        if col not in q: continue
        groups=list(q.groupby(device_col)) if device_col and device_col in q else [('Không phân nhóm thiết bị',q)]
        for j in range(0,len(groups),2):
            cols=st.columns(2)
            for k,(device,frame) in enumerate(groups[j:j+2]):
                with cols[k]:
                    g=frame.groupby(['model','Biểu diễn'])[col].mean().reset_index()
                    bars(g,col,label+(' · '+str(device) if device_col else ''),'all_cost_'+col+str(j+k))
    st.caption('Chi phí lấy từ thực nghiệm gốc; không so sánh trực tiếp tốc độ CPU/GPU. Dung lượng chưa phản ánh nén khi triển khai.')
    st.markdown('### Xuất kết quả')
    st.dataframe(q.drop(columns=['cm'],errors='ignore'),hide_index=True,use_container_width=True)
    st.download_button('Tải CSV theo cấu hình',q.drop(columns=['cm'],errors='ignore').to_csv(index=False).encode('utf-8-sig'),'overview_filtered.csv',mime='text/csv',key='all_csv')
    st.download_button('Tải toàn bộ 144 lượt đánh giá',path.read_bytes(),'results_all.csv',mime='text/csv',key='all_csv_full')
    if st.button('Tạo báo cáo HTML',key='all_html_create'):
        from html import escape
        parts=['<!doctype html><html lang="vi"><meta charset="utf-8"><title>PhishGuard AI – Tổng quan</title><body style="font-family:Arial;background:#091422;color:#e5edf8"><h1>PhishGuard AI – Tổng quan thực nghiệm</h1>',f'<p>{escape(test)} · {escape(split)} · Seed ma trận {escape(str(sd))} · {escape(rep)}</p><p>Chỉ số trung bình theo seed. Chi phí theo thiết bị, kích thước mô hình gốc.</p>']
        for i,fig in enumerate(charts):
            parts.append(fig.to_html(full_html=False,include_plotlyjs=True if i==0 else False))
        parts.append(summary.to_html(index=False))
        parts.append('</body></html>')
        st.download_button('Tải báo cáo HTML (xem ngoại tuyến)',''.join(parts).encode('utf-8'),'phishguard_overview.html',mime='text/html',key='all_html_download')

with dtab:
    overview()
