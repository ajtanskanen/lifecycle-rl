'''
Utils
'''

import gymnasium as gym
import numpy as np
from gymnasium import spaces, logger, utils, error
from gymnasium.utils import seeding
from IPython.display import display,HTML
import matplotlib.pyplot as plt 
import json
#from stable_baselines.common import set_global_seeds


import seaborn as sns
import matplotlib.font_manager as font_manager

def add_source(source,**csfont):
    plt.annotate(source, xy=(0.88,-0.1), xytext=(0,0), xycoords='axes fraction', textcoords='offset points', va='top', **csfont)

def get_palette_EK():
    colors1=['#003326','#05283d','#ff9d6a','#599956']
    colors2=['#295247','#2c495a','#fdaf89','#7cae79']
    colors3=['#88b2eb','#ffcb21','#e85c03']
    
    colors=['#295247','#7cae79','#ffcb21','#e85c03','#88b2eb','#2c495a','#fdaf89']
    
    return sns.color_palette(colors)
    
def setup_EK_fonts():
    pal=get_palette_EK()
    #csfont = {'fontname':'Comic Sans MS'}
    fontname='IBM Plex Sans'
    csfont = {'font':fontname,'family':fontname,'fontsize':15}
    #fontprop = font_manager.FontProperties(family=fontname,weight='normal',style='normal', size=12)
    custom_params = {"axes.spines.right": False, "axes.spines.top": False, "axes.spines.left": False, 'ytick.left': False}
    sns.set_theme(style="ticks", font=fontname,rc=custom_params)
    linecolors = {'color':'red'}
    
    return csfont,pal

def make_env(env_id, rank, kwargs, seed=None):
    """
    Utility function for multiprocessed env.#

    :param env_id: (str) the environment ID
    :param seed: (int) the inital seed for RNG
    :param rank: (int) index of the subprocess
    """
    def _init():
        env = gym.make(env_id,kwargs=kwargs)
        if seed is not None:
            env.seed(seed + rank + 100)
            env.env_seed(seed + rank + 100)

        # monitor enables various things, not used by default
        #print('monitor=',use_monitor)
        #if use_monitor:
        #    env = Monitor(env, self.log_dir, allow_early_resets=True)

        return env

#    if seed is not None:
#        set_global_seeds(seed)

    return _init()


def make_env3(env_id, rank, kwargs, seed=None):
    """
    Utility function for multiprocessed env.#

    :param env_id: (str) the environment ID
    :param seed: (int) the inital seed for RNG
    :param rank: (int) index of the subprocess
    """
    def _init():
        env = gym.make(env_id,kwargs=kwargs)
        if seed is not None:
            env.reset(seed=seed + rank)
            env.env_seed(seed + rank + 100)

        return env

    return _init()

def empirical_cdf(a,painot=None):
    # a is the data array, painot: havaintojen painot (sama muoto) tai None
    if painot is not None:
        a,w = np.ravel(a),np.ravel(painot).astype(float)
        jarj = np.argsort(a,kind='stable')
        w = w[jarj]
        return a[jarj],(np.cumsum(w)-w)/np.sum(w)
    x = np.sort(a,axis=None)
    y = np.arange(len(x))/float(len(x))
    
    return x,y

class Jakauma(list):
    '''
    Lista havaintoja (esim. päättyneiden työttömyysjaksojen kestot), jonka rinnalla kulkevat havaintojen ryhmäpainot
    (painot). Käyttäytyy kuten tavallinen lista, joten vanhat kutsut toimivat; kuviot lukevat painot jakauman_painot():lla.
    '''
    def __init__(self,arvot=(),painot=None):
        super().__init__(arvot)
        self.painot = [1.0]*len(self) if painot is None else list(painot)

    def lisaa(self,arvo,paino):
        self.append(arvo)
        self.painot.append(paino)

    def extend(self,muut):
        muut = list(muut) if not isinstance(muut,Jakauma) else muut
        self.painot.extend(jakauman_painot(muut))
        super().extend(muut)

def jakauman_painot(x) -> np.ndarray:
    '''
    Havaintojen painot; ykkösiä, jos x:llä ei ole painoja
    '''
    painot = getattr(x,'painot',None)
    return np.ones(np.shape(x)) if painot is None else np.asarray(painot,dtype=float)

def painotettu_keskiarvo(x,w=None) -> float:
    '''
    Keskiarvo painoilla w; NaN, jos havaintoja ei ole
    '''
    x = np.asarray(x,dtype=float)
    w = jakauman_painot(x) if w is None else np.asarray(w,dtype=float)
    s = np.sum(w)
    return np.sum(x*w)/s if s>0 else np.nan

def painotettu_mediaani(x,w) -> float:
    '''
    Mediaani painoilla w. Tasapainoilla sama kuin np.median (parillisella määrällä kahden keskimmäisen keskiarvo).
    '''
    x,w = np.ravel(x).astype(float),np.ravel(w).astype(float)
    if len(x)<1:
        return np.nan
    jarj = np.argsort(x,kind='stable')
    x,cw = x[jarj],np.cumsum(w[jarj])
    k = min(np.searchsorted(cw,0.5*cw[-1]*(1-1e-12)),len(x)-1)
    if k+1<len(x) and np.isclose(cw[k],0.5*cw[-1],rtol=1e-12,atol=0):
        return 0.5*(x[k]+x[k+1])
    return x[k]
    
def print_html(html):
    display(HTML(html))


def modify_offsettext(ax,text):
    '''
    For y axis
    '''
    x_pos = 0.0
    y_pos = 1.0
    horizontalalignment='left'
    verticalalignment='bottom'
    offset = ax.yaxis.get_offset_text()
    #value=offset.get_text()
#     value=float(value)
#     if value>=1e12:
#         text='biljoonaa'
#     elif value>1e9:
#         text=str(value/1e9)+' miljardia'
#     elif value==1e9:
#         text=' miljardia'
#     elif value>1e6:
#         text=str(value/1e6)+' miljoonaa'
#     elif value==1e6:
#         text='miljoonaa'
#     elif value>1e3:
#         text=str(value/1e3)+' tuhatta'
#     elif value==1e3:
#         text='tuhatta'

    offset.set_visible(False)
    ax.text(x_pos, y_pos, text, transform=ax.transAxes,
                   horizontalalignment=horizontalalignment,
                   verticalalignment=verticalalignment)    


    
def print_q(a):
    '''
    pretty printer for dict
    '''
    for x in a.keys():
        if a[x]>0 or a[x]<0:
            print('{}:{:.2f} '.format(x,a[x]),end='')
            
    print('')
        
class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        return super(NpEncoder, self).default(obj)



def get_palette_EK():
    colors1=['#003326','#05283d','#ff9d6a','#599956']
    colors2=['#295247','#2c495a','#fdaf89','#7cae79']
    colors3=['#88b2eb','#ffcb21','#e85c03']
    
    colors=['#295247','#7cae79','#ffcb21','#e85c03','#88b2eb','#2c495a','#fdaf89']
    
    return sns.color_palette(colors)
    
def get_style_EK():
    axes={'axes.facecolor': 'white',
     'axes.edgecolor': 'black',
     'axes.grid': False,
     'axes.axisbelow': 'line',
     'axes.labelcolor': 'black',
     'figure.facecolor': 'white',
     'grid.color': '#b0b0b0',
     'grid.linestyle': '-',
     'text.color': 'black',
     'xtick.color': 'black',
     'ytick.color': 'black',
     'xtick.direction': 'out',
     'ytick.direction': 'out',
     'lines.solid_capstyle': 'projecting',
     'patch.edgecolor': 'black',
     'patch.force_edgecolor': False,
     'image.cmap': 'viridis',
     'font.family': ['sans-serif'],
     'font.sans-serif': ['IBM Plex Sans',
      'DejaVu Sans',
      'Bitstream Vera Sans',
      'Computer Modern Sans Serif',
      'Lucida Grande',
      'Verdana',
      'Geneva',
      'Lucid',
      'Arial',
      'Helvetica',
      'Avant Garde',
      'sans-serif'],
     'xtick.bottom': True,
     'xtick.top': False,
     'ytick.left': True,
     'ytick.right': False,
     'axes.spines.left': False,
     'axes.spines.bottom': True,
     'axes.spines.right': False,
     'axes.spines.top': False}
     
    return axes
        
def lineplot(x,y,y2=None,y3=None,y4=None,y5=None,y6=None,
                label=None,label2=None,label3=None,label4=None,label5=None,label6=None,
                xlabel='',ylabel='',selite=False,source=None,xlim=None,ylim=None,figname=None,
                show=True,grayscale=False,legend_loc='upper right',ax=None):
    csfont,pal=setup_EK_fonts()
    #if grayscale:
    #    pal = sns.light_palette("black", 8, reverse = True)

    linestyle={'linewidth': 3}
    legendstyle={'frameon': False}

    if ax is not None:
        axs = ax
    else:
        fig, axs = plt.subplots()
        
    axs.plot(x,y,label=label,**linestyle)
    if y2 is not None:
        axs.plot(x,y2,label=label2,**linestyle)
    if y3 is not None:
        axs.plot(x,y3,label=label3,**linestyle)
    if y4 is not None:
        axs.plot(x,y4,label=label4,**linestyle)
    if y5 is not None:
        axs.plot(x,y5,label=label5,**linestyle)
    if y6 is not None:
        axs.plot(x,y6,label=label6,**linestyle)

    if selite:
        axs.legend(loc=legend_loc,**legendstyle)

    axs.set_xlabel(xlabel,**csfont)
    axs.set_ylabel(ylabel,**csfont)
    axs.grid(True,color='black',fillstyle='top',lw=0.5,axis='y',alpha=1.0)
    if xlim is not None:
        axs.set_xlim(xlim[0], xlim[1])
    if ylim is not None:
        axs.set_ylim(ylim[0], ylim[1])
    if source is not None:
        add_source(source,**csfont)
    if figname is not None:
        plt.savefig(figname+'.png', format='png', dpi=300)

    if show:
        plt.show()

def add_label(ax, text='(a)', x0=None, y0=None, **kwargs):
    '''
    Adds labels to multi-axis figures.
    '''
    from string import ascii_lowercase

    if isinstance(ax, np.ndarray):
        abc = [f'({letter})' for letter in list(ascii_lowercase)]

        f = ax.flat[0].get_figure()
        if y0 is None:
            y0 = f.subplotpars.top
        if x0 is None:
            x0 = f.subplotpars.left
        for i, _ax in enumerate(ax.flat):
            _ax.annotate(r'{} '.format(abc[i]),
                         xy=(-x0, y0), annotation_clip=False,
                         xycoords='axes fraction', weight='bold',
                         fontsize=plt.rcParams['font.size'],
                         va='bottom', **kwargs
                         )
    else:
        fig = ax.get_figure()
        if x0 is None:
            x0 = fig.subplotpars.left
        if y0 is None:
            y0 = fig.subplotpars.top
        #if plt.rcParams['text.usetex'] is True:
        #    ax.annotate(r'\textbf {{{}}}'.format(text),
        #                xy=(-x0, y0), annotation_clip=False,
        #                xycoords='axes fraction', weight='bold',
        #                fontsize=plt.rcParams['font.size'],
        #                va='top', **kwargs,
        #                )
        #else:
        ax.annotate(r'{}'.format(text),
                    xy=(-x0, y0), annotation_clip=False,
                    xycoords='axes fraction', weight='bold',
                    fontsize=plt.rcParams['font.size'],
                    )        