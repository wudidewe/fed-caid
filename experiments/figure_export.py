"""Export a figure as editable vectors and a white, high resolution RGB image."""

from io import BytesIO

from matplotlib import pyplot as plt
from PIL import Image


DPI = 1200


def save_figure(fig, directory, name):
    stem = directory / name
    metadata = {'Creator': 'Matplotlib', 'Title': name.replace('_', ' ')}
    try:
        with plt.rc_context({'pdf.fonttype': 42, 'svg.fonttype': 'none'}):
            for extension in ('.pdf', '.svg'):
                fig.savefig(stem.with_suffix(extension), facecolor='white', metadata=metadata)
        with BytesIO() as buffer:
            fig.savefig(buffer, format='png', dpi=DPI, facecolor='white')
            buffer.seek(0)
            with Image.open(buffer) as image:
                image.convert('RGB').save(stem.with_suffix('.png'), dpi=(DPI, DPI))
    finally:
        plt.close(fig)
