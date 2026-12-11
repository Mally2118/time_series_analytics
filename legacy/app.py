import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from engine import prepare, analyze

st.set_page_config(page_title='TimeSeries Analytics',layout='wide')
st.title('TimeSeries Analytics')
st.caption('Эконометрическое прогнозирование временных рядов')
f=st.file_uploader('Загрузите Excel или TSV',type=['xlsx','xls','tsv'])
if f is None: st.info('Загрузите файл. Примеры находятся в папке examples.'); st.stop()
try:
    if f.name.lower().endswith('.tsv'): df=pd.read_csv(f,sep='\t')
    else:
        book=pd.ExcelFile(f); sheet=st.selectbox('Лист Excel',book.sheet_names); df=pd.read_excel(book,sheet_name=sheet)
    st.dataframe(df.head(10))
    a,b=st.columns(2); date=a.selectbox('Дата',df.columns); value=b.selectbox('Значение',df.columns,index=min(1,len(df.columns)-1))
    s,freq,m=prepare(df,date,value)
except Exception as e: st.error(str(e)); st.stop()
a,b,c=st.columns(3); a.metric('Наблюдений',len(s)); b.metric('Частота',freq); c.metric('Период сезонности',m or 'Не задан')
h=st.number_input('Горизонт (периодов)',min_value=1,max_value=max(500,len(s)//5),value=max(1,len(s)//5),step=1,key=f'h_{f.name}_{len(s)}')
confidence=st.slider('Уровень прогнозного интервала, %',80,99,95)/100
try: result,scores,winner,params,k,failures=analyze(s,freq,m,h,confidence)
except Exception as e: st.error(str(e)); st.stop()
st.subheader('Сравнение моделей'); st.caption(f'Последние {k} наблюдений — проверка; первые {len(s)-k} — обучение. Прогноз всей проверки из одной точки.')
st.dataframe(pd.DataFrame(scores,columns=['Модель','MAE']),hide_index=True)
for failure in failures: st.warning(failure)
if not m or len(s)-k<2*m: st.caption('Хольта–Уинтерса исключена: нет поддерживаемого сезонного периода или двух полных циклов в обучении.')
st.success(f'Выбранная модель: {winner}. Переобучена на всех наблюдениях.')
fig=go.Figure(); fig.add_scatter(x=s.index,y=s.values,name='История',mode='lines')
fig.add_scatter(x=result.index,y=result['Нижняя граница'],line=dict(width=0),showlegend=False,hoverinfo='skip')
fig.add_scatter(x=result.index,y=result['Верхняя граница'],fill='tonexty',fillcolor='rgba(70,130,180,0.2)',line=dict(width=0),name=f'Интервал {confidence:.0%}')
fig.add_scatter(x=[s.index[-1],*result.index],y=[s.iloc[-1],*result['Прогноз']],name='Прогноз',line=dict(dash='dash'))
fig.update_layout(hovermode='x unified',xaxis_title='Дата',yaxis_title=str(value)); st.plotly_chart(fig,use_container_width=True)
st.dataframe(result); st.download_button('Скачать прогноз TSV',result.to_csv(sep='\t',index_label='Дата').encode('utf-8-sig'),'forecast.tsv','text/tab-separated-values')
with st.expander('Формулы и методика',expanded=True):
    st.markdown('**Наивная модель**'); st.latex(r'\hat y_{T+h}=y_T'); st.write('Последнее наблюдение переносится на весь горизонт.')
    st.markdown('**Метод Холта**'); st.latex(r'\ell_t=\alpha y_t+(1-\alpha)(\ell_{t-1}+b_{t-1})'); st.latex(r'b_t=\beta(\ell_t-\ell_{t-1})+(1-\beta)b_{t-1}'); st.latex(r'\hat y_{T+h}=\ell_T+hb_T')
    st.markdown('**Аддитивный Хольта–Уинтерса**'); st.latex(r'\ell_t=\alpha(y_t-s_{t-m})+(1-\alpha)(\ell_{t-1}+b_{t-1})'); st.latex(r'b_t=\beta(\ell_t-\ell_{t-1})+(1-\beta)b_{t-1}'); st.latex(r's_t=\gamma(y_t-\ell_{t-1}-b_{t-1})+(1-\gamma)s_{t-m}'); st.latex(r'\hat y_{T+h}=\ell_T+hb_T+s_{T-m+1+((h-1)\bmod m)}')
    st.write('y — наблюдение, ℓ — уровень, b — тренд, s — сезонная компонента, m — период, T — конец истории, h — шаг прогноза. α, β, γ — коэффициенты сглаживания, оцениваемые минимизацией суммы квадратов ошибок.')
    st.write('Оценённые параметры победителя:',params or 'Нет параметров сглаживания.')
    st.latex(r'MAE=\frac{1}{k}\sum_{i=1}^{k}|y_i-\hat y_i|')
    st.markdown('**Прогнозный интервал (бутстрэп)**'); st.latex(r'e_t=y_t-\hat y_{t|t-1},\quad e_t^c=e_t-\bar e'); st.write('Из центрированных ошибок выбираются с возвращением будущие инновации. Строятся 5000 траекторий: для наивной модели ошибки накапливаются, для остальных обновляются состояния по формулам сглаживания. На каждом горизонте берутся квантили.')
    st.latex(r'[Q_{(1-c)/2}(Y_h^*),Q_{(1+c)/2}(Y_h^*)]'); st.write('c — уровень интервала. Предполагаются независимые ошибки с постоянным распределением. Не учитывается неопределённость оценивания параметров; покрытие не гарантировано.')
