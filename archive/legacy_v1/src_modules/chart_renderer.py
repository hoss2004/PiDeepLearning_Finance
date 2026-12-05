"""
Chart Renderer using mplfinance:
Transforms rolling OHLCV windows into standardized 2D images for Computer Vision.
Includes both the candlestick price action and the volume panel.
"""

import os
import pandas as pd
import mplfinance as mpf
import matplotlib
matplotlib.use('Agg')  # Headless mode for servers/Colab/Kaggle
import matplotlib.pyplot as plt

def render_candlestick_window(
    window_df: pd.DataFrame, 
    save_path: str, 
    image_size: tuple = (128, 128),
    dpi: int = 72,
    show_axes: bool = False,
    annotation: dict = None
):
    """
    Renders an OHLCV window into a clean candlestick image with volume subplot.
    If show_axes=False: Saves image without spines/ticks for optimal CNN/YOLO feature extraction.
    If show_axes=True: Renders presentation-grade chart with date and price axes and optional bounding box annotations.
    """
    dir_name = os.path.dirname(save_path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
    
    # Custom high-contrast market style (Green = Up, Red = Down)
    mc = mpf.make_marketcolors(
        up='#26a69a', down='#ef5350',
        edge='inherit',
        wick={'up':'#26a69a', 'down':'#ef5350'},
        volume={'up':'#26a69a', 'down':'#ef5350'}
    )

    if show_axes:
        s = mpf.make_mpf_style(
            marketcolors=mc,
            gridstyle=':',
            gridcolor='#2D3748',
            facecolor='#131722',
            figcolor='#131722',
            rc={
                'text.color': 'white',
                'axes.labelcolor': '#CBD5E0',
                'xtick.color': '#CBD5E0',
                'ytick.color': '#CBD5E0',
                'font.size': 8
            }
        )
        fig_w = image_size[0] / dpi
        fig_h = image_size[1] / dpi

        fig, axlist = mpf.plot(
            window_df,
            type='candle',
            volume=True,
            style=s,
            figsize=(fig_w, fig_h),
            axisoff=False,
            ylabel='Price (TND)',
            ylabel_lower='Volume',
            datetime_format='%Y-%m-%d',
            xrotation=12,
            returnfig=True,
            tight_layout=True
        )

        # Draw localized pattern bounding box & neural classification annotation if provided
        if annotation and len(axlist) > 0:
            import matplotlib.patches as patches
            pattern_name = annotation.get('pattern_name', 'Pattern Formation')
            pattern_conf = annotation.get('pattern_conf', 0.50)
            candles = annotation.get('candles', 3)
            box_color = annotation.get('color', '#00E5FF')

            n_bars = len(window_df)
            candles = min(candles, n_bars)
            x_start = n_bars - candles - 0.4
            x_width = candles + 0.3

            low_val = float(window_df['Low'].iloc[-candles:].min())
            high_val = float(window_df['High'].iloc[-candles:].max())
            p_margin = (high_val - low_val) * 0.12 if high_val > low_val else high_val * 0.015
            y_min = low_val - p_margin
            y_height = (high_val + p_margin) - y_min

            # Semi-transparent highlight box
            rect_fill = patches.Rectangle(
                (x_start, y_min), x_width, y_height,
                linewidth=0, facecolor=box_color, alpha=0.15
            )
            axlist[0].add_patch(rect_fill)

            # High-visibility bounding box border
            rect_border = patches.Rectangle(
                (x_start, y_min), x_width, y_height,
                linewidth=2, edgecolor=box_color, facecolor='none'
            )
            axlist[0].add_patch(rect_border)

            # Informative neural detection & classification banner tag
            label_text = f" YOLOv8 Detection: {pattern_name}\n ResNet-18 Conf: {pattern_conf*100:.1f}%"
            axlist[0].text(
                x_start, y_min + y_height + (p_margin * 0.15),
                label_text,
                color=box_color,
                fontsize=8,
                fontweight='bold',
                verticalalignment='bottom',
                bbox=dict(
                    boxstyle='square,pad=0.25',
                    facecolor='#131722',
                    edgecolor=box_color,
                    linewidth=1.2,
                    alpha=0.92
                )
            )

        fig.savefig(save_path, dpi=dpi, facecolor=fig.get_facecolor(), bbox_inches='tight')
        plt.close(fig)
    else:
        s = mpf.make_mpf_style(
            marketcolors=mc,
            gridstyle='',
            facecolor='#131722',
            figcolor='#131722'
        )
        fig_w = image_size[0] / dpi
        fig_h = image_size[1] / dpi

        fig, axlist = mpf.plot(
            window_df,
            type='candle',
            volume=True,
            style=s,
            figsize=(fig_w, fig_h),
            axisoff=True,
            returnfig=True,
            tight_layout=True
        )
        fig.savefig(save_path, dpi=dpi, facecolor=fig.get_facecolor(), bbox_inches='tight')
        plt.close(fig)

    return save_path

def generate_image_dataset(
    df: pd.DataFrame, 
    output_dir: str, 
    window_size: int = 10,
    stride: int = 2
):
    """
    Slides a window across historical OHLCV data.
    Saves images into subfolders grouped by pattern class label.
    """
    records = []
    total_len = len(df)
    
    for i in range(window_size, total_len, stride):
        window = df.iloc[i - window_size:i]
        last_row = window.iloc[-1]
        
        label = last_row.get('Pattern_Label', 'No_Pattern')
        pattern_class = last_row.get('Pattern_Class', 0)
        
        date_str = str(window.index[-1]).split()[0]
        filename = f"{date_str}_{i}.png"
        save_path = os.path.join(output_dir, str(label), filename)
        
        try:
            render_candlestick_window(window, save_path)
            records.append({
                "image_path": save_path,
                "label": label,
                "class_id": pattern_class,
                "date": date_str
            })
        except Exception as e:
            continue
            
    return pd.DataFrame(records)
