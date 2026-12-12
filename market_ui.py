"""Display-only analytics; no changes to model inputs or training."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def market_stats(history):
    close = history['Close']
    returns = close.pct_change().dropna()
    drawdown = (close / close.cummax() - 1) * 100
    return returns, drawdown


def overview(history, row, csv_end, style):
    close = history['Close']
    st.subheader('Market snapshot')
    cols = st.columns(4)
    for c, name, key in zip(cols, ['Open','Session high','Session low','Previous close'], ['Open','High','Low',None]):
        v = row[key] if key else (close.iloc[-2] if len(close)>1 else np.nan)
        c.metric(name, f'{v:,.2f}' if pd.notna(v) else 'N/A')
    st.caption('Index levels in points · Selected trading session, not a streaming quote.')
    st.subheader('Performance across trading sessions')
    cols = st.columns(5)
    for c,n in zip(cols,[5,21,63,126,252]):
        v = (close.iloc[-1]/close.iloc[-n-1]-1)*100 if len(close)>n else None
        c.metric(f'{n} sessions', f'{v:+.2f}%' if v is not None else 'N/A')
    recent=history.tail(252)
    lo,hi=recent.Low.min(),recent.High.max()
    st.markdown('**Trailing 252-session price range**')
    st.progress(float(np.clip((row.Close-lo)/(hi-lo),0,1)) if hi>lo else 0.)
    st.caption(f'Low {lo:,.2f}  |  Selected close {row.Close:,.2f}  |  High {hi:,.2f} · {len(recent)} available sessions')


def technical(history, style):
    st.subheader('Technical workspace')
    period=st.radio('Chart window', [21,63,126,252], index=2, horizontal=True, format_func=lambda x:f'{x} sessions')
    h=history.copy()
    for n in [20,50,200]: h[f'SMA{n}']=h.Close.rolling(n).mean()
    h=h.tail(period)
    fig=go.Figure(go.Candlestick(x=h.Date,open=h.Open,high=h.High,low=h.Low,close=h.Close,name='NIFTY 50',increasing_line_color='#2DD4BF',decreasing_line_color='#FB7185'))
    for n,c in [(20,'#38BDF8'),(50,'#FBBF24'),(200,'#A78BFA')]:
        fig.add_scatter(x=h.Date,y=h[f'SMA{n}'],name=f'SMA {n}',line=dict(color=c,width=1.5))
    fig.update_layout(height=490,xaxis_rangeslider_visible=False,yaxis_title='Index points',legend=dict(orientation='h'),margin=dict(l=12,r=12,t=35,b=20))
    st.plotly_chart(style(fig),use_container_width=True)
    a,b=st.columns(2)
    r=go.Figure(go.Scatter(x=h.Date,y=h.RSI,name='RSI',line=dict(color='#A78BFA')))
    for y in [30,70]: r.add_hline(y=y,line_dash='dot',line_color='#94A3B8')
    r.update_layout(title='RSI (14 sessions)',height=300,yaxis_range=[0,100])
    a.plotly_chart(style(r),use_container_width=True)
    v=go.Figure([go.Scatter(x=h.Date,y=h[k],name=k.replace('Vol_','')+' sessions') for k in ['Vol_5','Vol_20']]); v.update_layout(title='Rolling daily volatility (%)',height=300)
    b.plotly_chart(style(v),use_container_width=True)
    st.caption('Moving averages describe historical trend. RSI above 70 or below 30 is a conventional momentum flag, not a trade instruction.')


def risk(history, style):
    st.subheader('Historical risk analytics')
    h=history.tail(252); returns,dd=market_stats(h)
    a,b,c=st.columns(3)
    a.metric('Annualized volatility',f'{returns.std()*np.sqrt(252)*100:.2f}%' if len(returns)>1 else 'N/A')
    b.metric('Maximum drawdown',f'{dd.min():.2f}%')
    c.metric('Daily 5th percentile',f'{returns.quantile(.05)*100:.2f}%' if len(returns) else 'N/A')
    a,b=st.columns(2)
    f=go.Figure(go.Scatter(x=h.Date,y=dd,fill='tozeroy',line=dict(color='#FB7185'))); f.update_layout(title='Drawdown from running peak (%)',height=330)
    a.plotly_chart(style(f),use_container_width=True)
    f=go.Figure(go.Histogram(x=returns*100,nbinsx=35,marker_color='#38BDF8')); f.update_layout(title='Daily return distribution (%)',height=330)
    b.plotly_chart(style(f),use_container_width=True)
    st.caption(f'Based on {len(h)} available sessions through the selected date. Annualization assumes 252 sessions; the empirical percentile is not a future loss guarantee.')


def fundamentals(row,csv_end):
    st.subheader('Index valuation')
    cols=st.columns(3)
    for c,k,label in zip(cols,['P/E','P/B','Div Yield %'],['Price / earnings','Price / book','Dividend yield']):
        v = row.get(k, np.nan)
        if isinstance(v, str):
            v = v.strip().replace(",", "").replace("%", "").replace("×", "")
        v = pd.to_numeric(v, errors="coerce")
        suffix = "%" if k == "Div Yield %" else "×"
        c.metric(label, f"{v:.2f}{suffix}" if pd.notna(v) and np.isfinite(v) else "N/A")
    if row.Date>csv_end: st.warning(f'Valuations are carried forward from the historical dataset ending {csv_end.date()}. They are not current valuations.')
    else: st.caption('Historical dataset valuation; missing values may have been carried forward.')
    st.markdown('P/E compares index valuation with earnings; P/B compares valuation with book equity; dividend yield expresses dividends relative to price. None is a standalone risk signal.')
    st.markdown('[Official historical index valuations](https://www.niftyindices.com/reports/historical-data)')


def explorer(history):
    st.subheader('Historical data explorer')
    n=st.selectbox('Rows to display',[30,90,252,1000],index=1)
    cols=[k for k in ['Date','Open','High','Low','Close','Return','Vol_5','Vol_20','RSI','P/E','P/B','Div Yield %'] if k in history]
    data=history[cols].tail(n).sort_values('Date',ascending=False)
    st.dataframe(data,hide_index=True,use_container_width=True)
    st.download_button('Download selected history (CSV)',data.to_csv(index=False),'niftypulse_history.csv','text/csv')
    st.caption('Daily historical observations; valuations may be carried forward. Data use is subject to source permissions.')
