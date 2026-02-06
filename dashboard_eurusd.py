from dash import Dash, html, dcc, Input, Output
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import os
from indicators import adaptive_laguerre_filter

# Configuration
CURRENCY_PAIR = "EURUSD"
DATA_DIR = Path("eurusd")
TICKS_DIR = Path("eurusd_ticks")

# Initialize Dash App
app = Dash(__name__)

# Get all available dates from filenames
csv_files = sorted(list(DATA_DIR.glob(f"{CURRENCY_PAIR}_*.csv")))
dates = [f.stem.split('_')[1] for f in csv_files]

app.layout = html.Div(style={'backgroundColor': '#1e1e2f', 'color': 'white', 'padding': '20px', 'fontFamily': 'Arial'}, children=[
    html.H1(f"{CURRENCY_PAIR} Daily Market Dashboard", style={'textAlign': 'center', 'color': '#00d2ff'}),
    
    html.Div([
        html.Label("Select Date:", style={'fontSize': '18px', 'marginBottom': '10px', 'display': 'block'}),
        dcc.Dropdown(
            id='date-dropdown',
            options=[{'label': d, 'value': d} for d in dates],
            value=dates[-1] if dates else None,
            style={'color': 'black', 'width': '300px'}
        ),
    ], style={'marginBottom': '20px'}),

    html.Div([
        html.Label("ALF Settings:", style={'fontSize': '16px', 'marginRight': '10px', 'fontWeight': 'bold'}),
        html.Label("Length:", style={'marginRight': '5px'}),
        dcc.Input(id='alf-length', type='number', value=14, min=1, step=1, style={'color': 'black', 'width': '60px', 'marginRight': '15px'}),
        html.Label("Median Length:", style={'marginRight': '5px'}),
        dcc.Input(id='alf-median-length', type='number', value=5, min=1, step=1, style={'color': 'black', 'width': '60px'}),
    ], style={'marginBottom': '30px', 'display': 'flex', 'alignItems': 'center'}),

    dcc.Graph(id='market-chart', style={'height': '70vh'}),
    
    html.Div(id='data-stats', style={'marginTop': '20px', 'fontSize': '16px', 'color': '#ccc'})
])

@app.callback(
    [Output('market-chart', 'figure'),
     Output('data-stats', 'children')],
    [Input('date-dropdown', 'value'),
     Input('alf-length', 'value'),
     Input('alf-median-length', 'value')]
)
def update_chart(selected_date, alf_length, alf_median_length):
    if not selected_date:
        return go.Figure(), "No data available."
    
    file_path = DATA_DIR / f"{CURRENCY_PAIR}_{selected_date}.csv"
    if not file_path.exists():
        return go.Figure(), f"File {file_path.name} not found."

    df = pd.read_csv(file_path)
    # Combine DATE and TIME for better sorting
    df['Datetime'] = pd.to_datetime(df['DATE'].astype(str) + ' ' + df['TIME'].astype(str))
    df = df.sort_values('Datetime')


    # Create Subplots: Row 1 = OHLC, Row 2 = Ticks
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, 
                        vertical_spacing=0.05, row_heights=[0.6, 0.4],
                        subplot_titles=(f"{CURRENCY_PAIR} OHLC", f"{CURRENCY_PAIR} Ticks"))

    # Add OHLC Candlestick
    fig.add_trace(go.Candlestick(
        x=df['Datetime'],
        open=df['OPEN'],
        high=df['HIGH'],
        low=df['LOW'],
        close=df['CLOSE'],
        name='OHLC'
    ), row=1, col=1)

    # Calculate and Add ALF Indicator
    try:
        # Default to standard values if inputs are invalid/empty
        l = int(alf_length) if alf_length else 14
        ml = int(alf_median_length) if alf_median_length else 5
        
        alf_values = adaptive_laguerre_filter(df['CLOSE'], length=l, median_length=ml)
        
        # Create colors based on Trend (Current > Prev = Green, else Red)
        # Shift alf by 1 to compare
        alf_prev = alf_values.shift(1)
        colors = ['#00ff00' if curr > prev else '#ff0000' for curr, prev in zip(alf_values, alf_prev)]
        # First point comparison is NaN, default to green or same as second
        if len(colors) > 0: colors[0] = colors[1] if len(colors) > 1 else '#00ff00'

        # Plot ALF - We use Markers + Line to show color changes clearly
        # Since plotting segments is heavy, we color the markers and keep a thin neutral line
        fig.add_trace(go.Scatter(
            x=df['Datetime'],
            y=alf_values,
            mode='lines+markers',
            name=f'ALF ({l}, {ml})',
            line=dict(color='gray', width=1),
            marker=dict(color=colors, size=4),
            opacity=0.8
        ), row=1, col=1)
    except Exception as e:
        print(f"Error calculating ALF: {e}")

    # Load Ticks Data
    # Filename format: PAIR_YYYY-MM-DD_ticks.parquet
    tick_file = TICKS_DIR / f"{CURRENCY_PAIR}_{selected_date}_ticks.parquet"
    if tick_file.exists():
        ticks_df = pd.read_parquet(tick_file)
        # Add Tick Data Line Chart
        fig.add_trace(go.Scatter(
            x=ticks_df['timestamp'],
            y=ticks_df['price'],
            mode='lines',
            name='Ticks',
            line=dict(color='#00ffcc', width=1),
            opacity=0.7
        ), row=2, col=1)
    else:
        # Placeholder if no tick data
        fig.add_annotation(text="No Tick Data Available", xref="paper", yref="paper",
                           x=0.5, y=0.2, showarrow=False, font=dict(color="white"))

    # Layout updates
    fig.update_layout(
        template='plotly_dark',
        title=f"{CURRENCY_PAIR} - {selected_date}",
        xaxis_rangeslider_visible=False,
        paper_bgcolor='#1e1e2f',
        plot_bgcolor='#1e1e2f',
        height=700,
        showlegend=True
    )
    
    # Update axes titles
    fig['layout']['yaxis']['title'] = 'Price'
    fig['layout']['yaxis2']['title'] = 'Tick Price'
    fig['layout']['xaxis2']['title'] = 'Time'

    stats_text = f"Records: {len(df)} | Open: {df['OPEN'].iloc[0]} | Close: {df['CLOSE'].iloc[-1]} | High: {df['HIGH'].max()} | Low: {df['LOW'].min()}"
    
    return fig, stats_text

if __name__ == '__main__':
    app.run(debug=True, port=8050)
