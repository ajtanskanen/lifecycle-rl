'''

    plotstats.py

    plots statistics that are used in producing employment statistics for the
    lifecycle model

'''

import h5py
import numpy as np
import numpy.ma as ma
import numpy_financial as npf
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import json
import ast
from scipy.stats import norm
from tabulate import tabulate
import pandas as pd
import scipy.optimize
from tqdm import tqdm_notebook as tqdm
from . empstats import Empstats
import fin_benefits
from fin_benefits import Labels
from scipy.stats import gaussian_kde
from .utils_v3 import empirical_cdf,print_html,modify_offsettext,add_source,setup_EK_fonts,lineplot,add_label
from .utils_v3 import jakauman_painot,painotettu_keskiarvo,painotettu_mediaani
import timeit
try:
    from IPython.display import display # taulukot notebookissa
except ImportError:
    display = print


#locale.setlocale(locale.LC_ALL, 'fi_FI')

def histogrammi(x,bins,**kw):
    '''np.histogram havaintojen ryhmäpainoilla (utils_v3.Jakauma); ilman painoja tavallinen lukumäärä'''
    return np.histogram(x,bins = bins,weights = jakauman_painot(x),**kw)

class PlotStats():
    def __init__(self,stats,timestep,n_time,n_emps,n_pop,env,minimal,min_age,max_age,min_retirementage,year = 2018,version = None,
        params = None,gamma = 0.92,lang = 'English'):
        self.version = version
        self.gamma = gamma
        self.params = params
        self.params['n_time'] = n_time
        self.params['n_emps'] = n_emps
        self.episodestats = stats

        self.complex_models = {1,2,3,4,5,6,7,8,9,10,11,12,104}
        self.recent_models = set([5,6,7,8,9,10,11,12])
        self.no_groups_models = {0,101}
        self.savings_models = {101,102,103,104}
        self.minimalmodels = set([0,101])
        self.ptmodels = set([5,6,7,8,9,10,11,12])

        self.lab = Labels()
        self.reset(timestep,n_time,n_emps,n_pop,env,minimal,min_age,max_age,min_retirementage,year,params = params,lang = lang)

    def set_episodestats(self,stats):
        self.episodestat = stats

    def reset(self,timestep,n_time,n_emps,n_pop,env,minimal,min_age,max_age,min_retirementage,year,version = None,params = None,lang = None,dynprog = False):
        self.min_age = min_age
        self.max_age = max_age
        self.min_retirementage = min_retirementage
        self.minimal = minimal

        if lang is None:
            self.language = 'English'
        else:
            self.language = lang

        #print('lang',self.language)

        if version is not None:
            self.version = version

        self.setup_labels()

        self.figformat = 'pdf'

        self.n_employment = n_emps
        self.n_time = n_time
        self.timestep = timestep # 0.25 = 3kk askel
        self.inv_timestep = int(np.round(1/self.timestep)) # pitää olla kokonaisluku
        #self.episodestats.n_pop = n_pop
        self.year = year
        self.env = env
        self.reaalinen_palkkojenkasvu = 0.016
        self.palkkakerroin = (0.8*1+0.2*1.0/(1+self.reaalinen_palkkojenkasvu))**self.timestep
        self.elakeindeksi = (0.2*1+0.8*1.0/(1+self.reaalinen_palkkojenkasvu))**self.timestep
        self.dynprog = dynprog

        if self.version in self.no_groups_models:
            self.n_groups = 1
        else:
            self.n_groups = 6
            
        self.empstats = Empstats(year = self.year,max_age = self.max_age,n_groups = self.n_groups,timestep = self.timestep,n_time = self.n_time,
                                min_age = self.min_age,lang=lang)
        
    def plot_various_groups(self,empstate=None,alive=None,figname = None,ax = None,plot_workforce = True):
        if empstate is not None and alive is not None:
            empstate_ratio = 100*empstate/alive
        else:
            empstate_ratio = 100*self.episodestats.empstate/self.episodestats.alive

        ratio_label = self.labels['osuus']
        if figname is not None:
            self.plot_states(empstate_ratio,ylabel = ratio_label,stack = True,figname = figname+'_stack',ax=ax,plot_workforce=plot_workforce)
        else:
            self.plot_states(empstate_ratio,ylabel = ratio_label,stack = True,ax=ax,plot_workforce=plot_workforce)

        if figname is not None:
            self.plot_states(empstate_ratio,ylabel = ratio_label,start_from = 60,stack = True,figname = figname+'_stack60',ax=ax,plot_workforce=False)
        else:
            self.plot_states(empstate_ratio,ylabel = ratio_label,start_from = 60,stack = True,ax=ax,plot_workforce=False)

        if self.version in self.complex_models:
            self.plot_states(empstate_ratio,ylabel = ratio_label,ylimit = 20,stack = False,ax=ax,plot_workforce=False)
            self.plot_states(empstate_ratio,ylabel = ratio_label,unemp = True,stack = False,ax=ax,plot_workforce=False)
            
    def compare_df(self,df1,df2,cctext1 = 'e/v',cctext1_new = None,cctext2 = 'toteuma',cctext2_new = None):
        if cctext1_new is None:
            cctext1_new = cctext1
        if cctext2_new is None:
            cctext2_new = cctext2

        df = df1.copy()
        #df[cctext2_new] = df2[cctext2]
        df[cctext2_new] = df2[cctext2]
        if cctext1_new is not None:
            df.rename(columns = {cctext1: cctext1_new},inplace = True)
        
        df['diff'] = df[cctext1_new]-df[cctext2_new]
        return df

    def compare_df3(self,df1,df2,df3,cctext1 = 'Baseline',cctext1_new = None,cctext2 = 'Model A e/v',cctext2_new = None,cctext3 = 'Model B e/v',cctext3_new = None):
        if cctext1_new is None:
            cctext1_new = cctext1
        if cctext2_new is None:
            cctext2_new = cctext2
        if cctext3_new is None:
            cctext3_new = cctext3

        df = pd.DataFrame(columns=[cctext1_new,cctext2_new,cctext3_new])
        df[cctext2_new] = df2[cctext2]-df1[cctext1]
        df[cctext3_new] = df3[cctext3]-df1[cctext1]
        df[cctext1_new] = df1[cctext1]

        return df
    
    def compare_df4(self,df1,df2,df3,df4,cctext1 = 'Baseline',cctext1_new = None,cctext2 = 'Model A e/v',cctext2_new = None,cctext3 = 'Model B e/v',cctext3_new = None,cctext4 = 'Model C e/v',cctext4_new = None):
        if cctext1_new is None:
            cctext1_new = cctext1
        if cctext2_new is None:
            cctext2_new = cctext2
        if cctext3_new is None:
            cctext3_new = cctext3
        if cctext4_new is None:
            cctext4_new = cctext4

        df = pd.DataFrame(columns=[cctext1_new,cctext2_new,cctext3_new,cctext4_new])
        df[cctext2_new] = df2[cctext2]-df1[cctext1]
        df[cctext3_new] = df3[cctext3]-df1[cctext1]
        df[cctext4_new] = df4[cctext4]-df1[cctext1]
        df[cctext1_new] = df1[cctext1]

        return df    

    def compare_against(self,cc = None,cctext = 'toteuma',selftext = '',gender=False,g=0,grayscale = False):
        if self.version in self.complex_models:
            if gender:
                if g == 0:
                    gname = 'Miehet'
                else:
                    gname = 'Naiset'
                print('Comparison of genders:'+gname)
            else:
                q = self.episodestats.comp_budget(scale = True)
                if cc is None:
                    q_stat = self.empstats.stat_budget()
                else:
                    q_stat = cc.episodestats.comp_budget(scale = True)

                df1 = pd.DataFrame.from_dict(q,orient = 'index',columns = [selftext+'me/y'])
                df1.loc[:,selftext+'me/y'] = df1.loc[:,selftext+'me/y'] / 1_000_000
                df2 = pd.DataFrame.from_dict(q_stat,orient = 'index',columns = [cctext])
                df2.loc[:,cctext] = df2.loc[:,cctext] / 1_000_000
                df = self.compare_df(df1,df2,cctext1 = selftext+'me/y',cctext2 = cctext,cctext2_new = cctext)

                print('Rahavirrat skaalattuna väestötasolle')
                print(tabulate(df, headers = 'keys', tablefmt = 'psql', floatfmt = ",.0f"))

            if gender:
                q = self.episodestats.comp_participants_by_sex(scale = True,lkm = False,g = g)
                q_lkm = self.episodestats.comp_participants_by_sex(scale = True,lkm = True,g = g)
            else:
                q = self.episodestats.comp_participants(scale = True,lkm = False)
                q_lkm = self.episodestats.comp_participants(scale = True,lkm = True)

            if cc is None:
                if gender: # empstatsissa ei ole sukupuolittaisia vertailutietoja; tulostetaan vain malli
                    q_stat,q_days = None,None
                else:
                    q_stat = self.empstats.stat_participants(scale = True,lkm = True)
                    q_days = self.empstats.stat_days()
            else:
                if gender:
                    q_stat = cc.episodestats.comp_participants_by_sex(scale = True,lkm = True,g = g)
                    q_days = cc.episodestats.comp_participants_by_sex(scale = True,lkm = False,g = g)
                else:
                    q_stat = cc.episodestats.comp_participants(scale = True,lkm = True)
                    q_days = cc.episodestats.comp_participants(scale = True,lkm = False)

            df1 = pd.DataFrame.from_dict(q,orient = 'index',columns = ['estimate (py)'])
            df4 = pd.DataFrame.from_dict(q_lkm,orient = 'index',columns = ['estimate (#)'])

            df = df1.copy()
            if q_days is not None:
                df2 = pd.DataFrame.from_dict(q_days,orient = 'index',columns = [cctext+' (py)'])
                df[cctext+' (py)'] = df2[cctext+' (py)']
                df['diff (py)'] = df['estimate (py)']-df[cctext+' (py)']

            print('Henkilövuosia töissä väestötasolla')
            print(tabulate(df, headers = 'keys', tablefmt = 'psql', floatfmt = ",.0f"))

            df = df4.copy()
            if q_stat is not None:
                df5 = pd.DataFrame.from_dict(q_stat,orient = 'index',columns = [cctext+' (#)'])
                df[cctext+' (#)'] = df5[cctext+' (#)']
                df['diff (#)'] = df['estimate (#)']-df[cctext+' (#)']
            print('Henkilöiden lkm tiloissa väestötasolla')
            print(tabulate(df, headers = 'keys', tablefmt = 'psql', floatfmt = ",.0f"))
        else:
            q = self.episodestats.comp_participants(scale = True)
            q_stat = self.empstats.stat_participants()
            q_days = self.empstats.stat_days()
            df1 = pd.DataFrame.from_dict(q,orient = 'index',columns = ['estimate (py)'])
            df2 = pd.DataFrame.from_dict(q_stat,orient = 'index',columns = ['toteuma'])
            df3 = pd.DataFrame.from_dict(q_days,orient = 'index',columns = ['htv_tot'])

            df = df1.copy()
            df[self.output_labels['toteuma (#)']] = df2['toteuma']
            df[self.output_labels['toteuma (py)']] = df3['htv_tot']
            df[self.output_labels['diff (py)']] = df['estimate (py)']-df[self.output_labels['toteuma (py)']]

            print('Henkilöitä tiloissa skaalattuna väestötasolle')
            #converted = to_millions_table(df)
            print(tabulate(df, headers = 'keys', tablefmt = 'psql', floatfmt = ",.0f"))    

    def compare_against_gender(self,cc = None,cctext = 'toteuma',selftext = 'base',grayscale = False,to_latex=False):
        '''
        compare_against_genders - compares how gender variables change in a reform.
        
        :param self: the first lifecycle class
        :param cc: the second lifecycle class
        :param cctext: name of cc
        :param selftext: name of self
        :param grayscale: plot figures in grayscale or not

        '''
        q_men = self.episodestats.comp_participants_by_sex(scale = True,lkm = False,g = 0)
        q_women = self.episodestats.comp_participants_by_sex(scale = True,lkm = False,g = 1)
        q_lkm_men = self.episodestats.comp_participants_by_sex(scale = True,lkm = True,g = 0)
        q_lkm_women = self.episodestats.comp_participants_by_sex(scale = True,lkm = True,g = 1)

        if cc is None:
            print('compare_against_gender: sukupuolittaisia vertailutietoja ei ole, anna vertailumalli cc')
            return
        else:
            q_stat_men = cc.episodestats.comp_participants_by_sex(scale = True,lkm = True,g = 0)
            q_stat_women = cc.episodestats.comp_participants_by_sex(scale = True,lkm = True,g = 1)
            q_days_men = cc.episodestats.comp_participants_by_sex(scale = True,lkm = False,g = 0)
            q_days_women = cc.episodestats.comp_participants_by_sex(scale = True,lkm = False,g = 1)

        df1_men = pd.DataFrame.from_dict(q_men,orient = 'index',columns = [selftext+' men (py)'])
        df2_men = pd.DataFrame.from_dict(q_days_men,orient = 'index',columns = [cctext+' men (py)'])
        df1_women = pd.DataFrame.from_dict(q_women,orient = 'index',columns = [selftext+' women (py)'])
        df2_women = pd.DataFrame.from_dict(q_days_women,orient = 'index',columns = [cctext+' women (py)'])
        df4_men = pd.DataFrame.from_dict(q_lkm_men,orient = 'index',columns = [selftext+' men (#)'])
        df4_women = pd.DataFrame.from_dict(q_lkm_women,orient = 'index',columns = [selftext+' women (#)'])
        df5_men = pd.DataFrame.from_dict(q_stat_men,orient = 'index',columns = [cctext+' men (#)'])
        df5_women = pd.DataFrame.from_dict(q_stat_women,orient = 'index',columns = [cctext+' women (#)'])

        df = pd.DataFrame() #df1_men.copy()
        df['diff men (py)'] = df1_men[selftext+' men (py)']-df2_men[cctext+' men (py)']
        df['diff women (py)'] = df1_women[selftext+' women (py)']-df2_women[cctext+' women (py)']

        print('Henkilövuosia töissä väestötasolla')
        if to_latex:
            print(df.to_latex(float_format="{:,.0f}".format))
        else:
            print(tabulate(df, headers = 'keys', tablefmt = 'psql', floatfmt = ",.0f"))

        df = df1_men.copy()
        df[cctext+' m (py)'] = df2_men[cctext+' men (py)']
        df[selftext+' w (py)'] = df1_women[selftext+' women (py)']
        df[cctext+' w (py)'] = df2_women[cctext+' women (py)']

        print('Henkilövuosia töissä väestötasolla')
        if to_latex:
            print(df.to_latex(float_format="{:,.0f}".format))
        else:
            print(tabulate(df, headers = 'keys', tablefmt = 'psql', floatfmt = ",.0f"))
        df = pd.DataFrame() #df4.copy()
        df['diff men (#)'] = df4_men[selftext+' men (#)']-df5_men[cctext+' men (#)']
        df['diff women (#)'] = df4_women[selftext+' women (#)']-df5_women[cctext+' women (#)']
        print('Henkilöiden lkm tiloissa väestötasolla')
        if to_latex:
            print(df.to_latex(float_format="{:.0f}".format))
        else:
            print(tabulate(df, headers = 'keys', tablefmt = 'psql', floatfmt = ",.0f"))
        
        df = df4_men.copy()
        df[cctext+' m (#)'] = df5_men[cctext+' men (#)']
        df[selftext+' w (#)'] = df4_women[selftext+' women (#)']
        df[cctext+' w (#)'] = df5_women[cctext+' women (#)']
        print('Henkilöiden lkm tiloissa väestötasolla')
        if to_latex:
            print(df.to_latex(float_format="{:,.0f}".format))
        else:
            print(tabulate(df, headers = 'keys', tablefmt = 'psql', floatfmt = ",.0f"))

        q_men = self.episodestats.comp_budget(scale = True,gender=True,g=0)
        q_women = self.episodestats.comp_budget(scale = True,gender=True,g=1)
        q_cc_men = cc.episodestats.comp_budget(scale = True,gender=True,g=0)
        q_cc_women = cc.episodestats.comp_budget(scale = True,gender=True,g=1)
        df1_men = pd.DataFrame.from_dict(q_men,orient = 'index',columns = [selftext+' men (e)'])
        df2_men = pd.DataFrame.from_dict(q_cc_men,orient = 'index',columns = [cctext+' men (e)'])
        df1_women = pd.DataFrame.from_dict(q_women,orient = 'index',columns = [selftext+' women (e)'])
        df2_women = pd.DataFrame.from_dict(q_cc_women,orient = 'index',columns = [cctext+' women (e)'])

        df1_men.loc[:,selftext+' men (e)'] = df1_men.loc[:,selftext+' men (e)'] / 1_000_000
        df2_men.loc[:,cctext+' men (e)'] = df2_men.loc[:,cctext+' men (e)'] / 1_000_000
        df1_women.loc[:,selftext+' women (e)'] = df1_women.loc[:,selftext+' women (e)'] / 1_000_000
        df2_women.loc[:,cctext+' women (e)'] = df2_women.loc[:,cctext+' women (e)'] / 1_000_000
        
        df = df1_men.copy()
        df[cctext+' m (e)'] = df2_men[cctext+' men (e)']
        df[selftext+' w (e)'] = df1_women[selftext+' women (e)']
        df[cctext+' w (e)'] = df2_women[cctext+' women (e)']
        print('Budget')
        if to_latex:
            print(df.to_latex(float_format="{:,.0f}".format))
        else:
            print(tabulate(df, headers = 'keys', tablefmt = 'psql', floatfmt = ",.0f"))

        df = pd.DataFrame()
        df['diff men (e)'] = df1_men[selftext+' men (e)']-df2_men[cctext+' men (e)']
        df['diff women (e)'] = df1_women[selftext+' women (e)']-df2_women[cctext+' women (e)']
        print('Diff Budget')
        if to_latex:
            print(df.to_latex(float_format="{:,.0f}".format))
        else:
            print(tabulate(df, headers = 'keys', tablefmt = 'psql', floatfmt = ",.0f"))

    def compare_against_group(self,cc = None,cctext = 'toteuma',selftext = 'base',grayscale = False,to_latex=False):
        for g in range(6):
            self.compare_against_g(cc = cc,g=g,cctext = cctext,selftext = selftext,grayscale = grayscale,to_latex=to_latex)

    def compare_against_g(self,cc = None,g=0,cctext = 'toteuma',selftext = 'base',grayscale = False,to_latex=False):
        '''
        compare_against_g - compares how group g variables change in a reform.
        
        :param self: the first lifecycle class
        :param cc: the second lifecycle class
        :param cctext: name of cc
        :param selftext: name of self
        :param grayscale: plot figures in grayscale or not

        '''
        q_group = self.episodestats.comp_participants_by_group(scale = True,lkm = False,g = g)
        q_lkm_group = self.episodestats.comp_participants_by_group(scale = True,lkm = True,g = g)

        if cc is None:
            print('compare_against_g: ryhmittäisiä vertailutietoja ei ole, anna vertailumalli cc')
            return
        else:
            q_stat_group = cc.episodestats.comp_participants_by_group(scale = True,lkm = True,g = g)
            q_days_group = cc.episodestats.comp_participants_by_group(scale = True,lkm = False,g = g)

        df1_men = pd.DataFrame.from_dict(q_group,orient = 'index',columns = [selftext+f' g{g} (py)'])
        df2_men = pd.DataFrame.from_dict(q_days_group,orient = 'index',columns = [cctext+f' g{g} (py)'])
        df4_men = pd.DataFrame.from_dict(q_lkm_group,orient = 'index',columns = [selftext+f' g{g} (#)'])
        df5_men = pd.DataFrame.from_dict(q_stat_group,orient = 'index',columns = [cctext+f' g{g} (#)'])

        df = pd.DataFrame() #df1_men.copy()
        df['diff men (py)'] = df1_men[selftext+f' g{g} (py)']-df2_men[cctext+f' g{g} (py)']

        print('Group g'+str(g))
        print('Henkilövuosia töissä väestötasolla')
        if to_latex:
            print(df.to_latex(float_format="{:,.0f}".format))
        else:
            print(tabulate(df, headers = 'keys', tablefmt = 'psql', floatfmt = ",.0f"))

        df = df1_men.copy()
        df[cctext+f' g{g} (py)'] = df2_men[cctext+f' g{g} (py)']

        if to_latex:
            print(df.to_latex(float_format="{:,.0f}".format))
        else:
            print(tabulate(df, headers = 'keys', tablefmt = 'psql', floatfmt = ",.0f"))
        df = pd.DataFrame() #df4.copy()
        df[f'diff g{g}  (#)'] = df4_men[selftext+f' g{g} (#)']-df5_men[cctext+f' g{g} (#)']
        if to_latex:
            print(df.to_latex(float_format="{:.0f}".format))
        else:
            print(tabulate(df, headers = 'keys', tablefmt = 'psql', floatfmt = ",.0f"))
        
        df = df4_men.copy()
        df[cctext+f' g{g} (#)'] = df5_men[cctext+f' g{g} (#)']
        if to_latex:
            print(df.to_latex(float_format="{:,.0f}".format))
        else:
            print(tabulate(df, headers = 'keys', tablefmt = 'psql', floatfmt = ",.0f"))

        q_men = self.episodestats.comp_budget(scale = True,gender=True,g=0)
        q_cc_men = cc.episodestats.comp_budget(scale = True,gender=True,g=0)
        df1_men = pd.DataFrame.from_dict(q_men,orient = 'index',columns = [selftext+' men (e)'])
        df2_men = pd.DataFrame.from_dict(q_cc_men,orient = 'index',columns = [cctext+' men (e)'])

        df1_men.loc[:,selftext+' men (e)'] = df1_men.loc[:,selftext+' men (e)'] / 1_000_000
        df2_men.loc[:,cctext+' men (e)'] = df2_men.loc[:,cctext+' men (e)'] / 1_000_000
        
        df = df1_men.copy()
        df[cctext+' m (e)'] = df2_men[cctext+' men (e)']
        print('Budget')
        if to_latex:
            print(df.to_latex(float_format="{:,.0f}".format))
        else:
            print(tabulate(df, headers = 'keys', tablefmt = 'psql', floatfmt = ",.0f"))

        df = pd.DataFrame()
        df['diff men (e)'] = df1_men[selftext+' men (e)']-df2_men[cctext+' men (e)']
        print('Diff Budget')
        if to_latex:
            print(df.to_latex(float_format="{:,.0f}".format))
        else:
            print(tabulate(df, headers = 'keys', tablefmt = 'psql', floatfmt = ",.0f"))            


    def compare_against3(self,cc,cc3,cc4=None,cctext = 'Model A',cc3text='Model B',cc4text=None,selftext = 'baseline',to_latex = False,grayscale = False):
        q = self.episodestats.comp_budget(scale = True)
        q_stat = cc.episodestats.comp_budget(scale = True)
        q_stat3 = cc3.episodestats.comp_budget(scale = True)

        df1 = pd.DataFrame.from_dict(q,orient = 'index',columns = ['me/y'])
        df1.loc[:,selftext] = df1.loc[:,'me/y'] / 1_000_000
        df2 = pd.DataFrame.from_dict(q_stat,orient = 'index',columns = [cctext])
        df2.loc[:,cctext] = df2.loc[:,cctext] / 1_000_000
        df3 = pd.DataFrame.from_dict(q_stat3,orient = 'index',columns = [cc3text])
        df3.loc[:,cc3text] = df3.loc[:,cc3text] / 1_000_000
        if cc4 is not None:
            q_stat4 = cc4.episodestats.comp_budget(scale = True)
            df4 = pd.DataFrame.from_dict(q_stat4,orient = 'index',columns = [cc4text])
            df4.loc[:,cc4text] = df4.loc[:,cc4text] / 1_000_000
            df = self.compare_df4(df1,df2,df3,df4,cctext1 = selftext,cctext2 = cctext,cctext3 = cc3text,cctext4=cc4text)
        else:
            df = self.compare_df3(df1,df2,df3,cctext1 = selftext,cctext2 = cctext,cctext3 = cc3text)

        print('Rahavirrat skaalattuna väestötasolle')
        if to_latex:
            print(self.sel_subset(df,7).to_latex())
            print(self.sel_subset(df,8).to_latex())
        else:
            print(tabulate(df, headers = 'keys', tablefmt = 'psql', floatfmt = ",.0f"))

        q = self.episodestats.comp_participants(scale = True,lkm = False)
        q_lkm = self.episodestats.comp_participants(scale = True,lkm = True)

        q_stat = cc.episodestats.comp_participants(scale = True,lkm = True)
        q_days = cc.episodestats.comp_participants(scale = True,lkm = False)
        q_stat3 = cc3.episodestats.comp_participants(scale = True,lkm = True)
        q_days3 = cc3.episodestats.comp_participants(scale = True,lkm = False)

        df1 = pd.DataFrame.from_dict(q,orient = 'index',columns = [selftext+' (py)'])
        df2 = pd.DataFrame.from_dict(q_days,orient = 'index',columns = [cctext+' (py)'])
        df3 = pd.DataFrame.from_dict(q_days3,orient = 'index',columns = [cc3text+' (py)'])
        df4 = pd.DataFrame.from_dict(q_lkm,orient = 'index',columns = [selftext+' (#)'])
        df5 = pd.DataFrame.from_dict(q_stat,orient = 'index',columns = [cctext+' (#)'])
        df6 = pd.DataFrame.from_dict(q_stat3,orient = 'index',columns = [cc3text+' (#)'])

        df = self.compare_df3(df1,df2,df3,cctext1 = selftext+' (py)',cctext2 = cctext+' (py)',cctext3 = cc3text+' (py)')        
        print('Henkilövuosia töissä väestötasolla')
        if to_latex:
            print(self.sel_subset(df,6).to_latex())
        else:
            print(tabulate(df, headers = 'keys', tablefmt = 'psql', floatfmt = ",.0f"))

        df = self.compare_df3(df4,df5,df6,cctext1 = selftext+' (#)',cctext2 = cctext+' (#)',cctext3 = cc3text+' (#)')        
        print('Henkilöiden lkm tiloissa väestötasolla')
        if to_latex:
            print(self.sel_subset(df,6).to_latex())
        else:
            print(tabulate(df, headers = 'keys', tablefmt = 'psql', floatfmt = ",.0f")) 

    def compare_disab(self,cc = None, xstart = None,xend = None, label1 = 'toteuma',label2='self',figname=None,ax=None):
        # fig,ax = plt.subplots()
        # leg = 'TK Miehet'
        if cc is None:
            print('compare_disab: anna vertailumalli cc')
            return
        tk1 = np.sum(self.episodestats.gempstate[:,3,:],axis = 1)
        tk2 = np.sum(cc.episodestats.gempstate[:,3,:],axis = 1)
        alive1 = np.zeros((self.episodestats.galive.shape[0],1))
        alive2 = np.zeros((cc.episodestats.galive.shape[0],1))
        alive1[:,0] = np.sum(self.episodestats.galive[:,:],1)
        alive2[:,0] = np.sum(cc.episodestats.galive[:,:],1)

        tk1 = np.reshape(tk1,(self.episodestats.galive.shape[0],1))
        tk2 = np.reshape(tk2,(cc.episodestats.galive.shape[0],1))
        osuus1 = 100*tk1/alive1
        osuus2 = 100*tk2/alive2
        x = np.linspace(self.min_age,self.max_age,self.n_time)

        # ax.plot(x,osuus1,label = label1)
        # ax.plot(x,osuus2,label = label2)
        # ax.set_xlabel(self.labels['age'])
        # ax.set_ylabel(self.labels['ratio'])
        # ax.legend(bbox_to_anchor = (1.05, 1), loc = 2, borderaxespad = 0.)
        # if xstart is not None:
        #     ax.set_xlim([xstart,xend])
        # if figname is not None:
        #     plt.savefig(figname+'disab.'+self.figformat, format = self.figformat)

        # plt.show()

        if figname is not None:
            fname = figname+'disab2.'+self.figformat
        else:
            fname = None
        if ax is not None:
            show = False
        else:
            show = True

        lineplot(x,osuus1,y2 = osuus2,xlim = [20,75],#ylim = [0,100],
                 label = label1,label2 = label2,xlabel = self.labels['age'],ylabel = self.labels['ratio'],
                 selite = True,figname = fname,legend_loc='upper left',ax = ax,show = show)

    def render_dist(self,grayscale = False,figname = None,palette_EK = True):

        if grayscale:
            plt.style.use('grayscale')
            plt.rcParams['figure.facecolor'] = 'white' 

        if palette_EK:
            csfont,pal = setup_EK_fonts()
        else:
            csfont = {}

        print_html('<h1>Unemp</h1>')
        #self.plot_unemp(unempratio = True,figname = figname)
        #self.plot_unemp(unempratio = False)
        #self.plot_unemp_group()

        #if self.version in self.complex_models:
        #    self.plot_unemp_shares()
        #    self.plot_kassanjasen()
        #    self.plot_pinkslip()

        if self.episodestats.save_pop:
            self.plot_unemp_durations(figname = figname) # otsikko "Työttömyyden kesto", selitykset ja kuviot
            
    def plot_results_groups(self,grayscale = False,figname = None,palette_EK = True):

        if grayscale:
            plt.style.use('grayscale')
            plt.rcParams['figure.facecolor'] = 'white' 

        if palette_EK:
            csfont,pal = setup_EK_fonts()
        else:
            csfont = {}

        print_html('<h1>Statistics</h1>')
        
        if self.episodestats.save_pop:
            net1,eqnet1 = self.episodestats.comp_total_netincome()
            print(f'netincome {net1:.2f} eq {eqnet1:.3f}')

        self.compare_against()

        print_html('<h2>Simulation stats</h2>')
        print('Simulated individuals',self.episodestats.n_pop)
        print('Simulated on',self.episodestats.date_time)
        print('Ajo:',self.episodestats.run_info_text())


    def plot_results(self,level=4,grayscale = False,figname = None,palette_EK = True):

        if grayscale:
            plt.style.use('grayscale')
            plt.rcParams['figure.facecolor'] = 'white' 

        if palette_EK:
            csfont,pal = setup_EK_fonts()
        else:
            csfont = {}

        print_html('<h1>Statistics</h1>')
        
        if self.episodestats.save_pop:
            net1,eqnet1 = self.episodestats.comp_total_netincome()
            print(f'netincome {net1:.2f} eq {eqnet1:.3f}')

        if self.version in self.complex_models:
            self.compare_against()
        else:
            q = self.episodestats.comp_participants(scale = True)
            q_stat = self.empstats.stat_participants(lkm = False)
            q_days = self.empstats.stat_days()
            df1 = pd.DataFrame.from_dict(q,orient = 'index',columns = ['estimate (py)'])
            df2 = pd.DataFrame.from_dict(q_stat,orient = 'index',columns = ['toteuma'])
            df3 = pd.DataFrame.from_dict(q_days,orient = 'index',columns = ['htv_tot'])

            df = df1.copy()
            df[self.output_labels['toteuma (#)']] = df2['toteuma']
            df[self.output_labels['toteuma (py)']] = df3['htv_tot']
            df[self.output_labels['diff (py)']] = df['estimate (py)']-df[self.output_labels['toteuma (py)']]

            print('Henkilöitä tiloissa skaalattuna väestötasolle')
            print(tabulate(df, headers = 'keys', tablefmt = 'psql', floatfmt = ",.0f"))
            #print(tabulate(df, headers = 'keys', tablefmt = 'latex', floatfmt = ",.0f")) # FIXME

        print_html('<h2>Simulation stats</h2>')
        print('Simulated individuals',self.episodestats.n_pop)
        print('Simulated on',self.episodestats.date_time)
        print('Ajo:',self.episodestats.run_info_text())
        self.print_migration()

        print_html('<h2>Tilastot</h2>')

        emp_htv2 = np.sum(self.episodestats.emp_htv,axis = 1)

        tyoll_osuus1,htv_osuus1,tyot_osuus1,kokotyo_osuus1,osatyo_osuus1 = \
            self.episodestats.comp_employed_ratio(self.episodestats.empstate,emp_htv = emp_htv2)
        htv1,tyolliset1,tyottomat1,osatyolliset1,kokotyolliset1,tyollaste1,osata1,kokota1,tyot_aste1 = \
            self.episodestats.comp_unemp_simstats_aggregate(self.episodestats.empstate,scale_time = True,start = 20,end = 64,emp_htv = emp_htv2)

        tyollaste = tyollaste1*100
        tyotaste = tyot_aste1*100 # työttömät/(työlliset+työttömät) 20-64-vuotiailla
        tyovoimatutk_tyollaste = self.empstats.get_tyollisyysaste_tyovoimatutkimus(self.year)
        tyovoimatutk_tytaste = self.empstats.get_tyottomyysaste_tyovoimatutkimus(self.year)
        self.print_group_weights()
        print('\nSic! Työllisyysaste vastaa työvoimatilaston laskutapaa!')
        print(f'Työllisyysaste 20-64: {tyollaste:.2f}% (työvoimatutkimus {tyovoimatutk_tyollaste:.2f}%)')
        print(f'Työttömyysaste 20-64: {tyotaste:.2f}% (työvoimatutkimus {tyovoimatutk_tytaste:.2f}%)')
        
        gini = self.empstats.get_gini(self.year)
        if self.episodestats.gini_coef is None:
            self.episodestats.gini_coef = self.episodestats.comp_gini()

        print('Gini coefficient is {:.3f} (havainto {:.3f})'.format(self.episodestats.gini_coef,gini))

        print('\nPienituloisuus: vuotuiset ekvivalentit kotitaloustulot, henkilöpainot (myös lapset); vanhemmat 18-90-vuotiaita')
        abs_pienituloisuus = 12000
        p50,p60,pt = self.episodestats.comp_pienituloisuus(level = abs_pienituloisuus)
        print('Pienituloisuus 50%: {:.2f}%; 60%: {:.2f}%; abs 1000 e/kk {:.2f}%'.format(100*p50,100*p60,100*pt))

        if level>2:
            print_html('<h2>Sovite</h2>')
            discounted_reward,undiscounted_reward = self.episodestats.get_reward(recomp=False)
            print('Real discounted reward from start {}'.format(discounted_reward))

        print_html('<h2>Työssä</h2>')
        self.plot_emp(figname = figname,palette_EK = palette_EK)
        if self.episodestats.save_pop: # taustan mukaan eriteltynä tarvitaan henkilötason tiedot
            self.plot_emp_by_background(figname = figname,palette_EK = palette_EK)
            self.plot_emp_foreign(figname = figname)
        if self.version in self.complex_models:
            # pareittain: sukupuolittain | ryhmittäin, sinkut ja parit | sukupuolittain
            self.plot_pair(lambda ax: self.plot_gender_emp(ax = ax),lambda ax: self.plot_group_emp(ax = ax),
                           titles = ('Työllisyysaste sukupuolittain','Työllisyysaste ryhmittäin'),
                           figname = None if figname is None else figname+'tyollisyysaste_spk')
            if self.episodestats.save_pop:
                self.plot_pair(lambda ax: self.plot_singles(ax = ax),lambda ax: self.plot_singles_gender(ax = ax),
                               titles = ('Sinkut ja parit','Sinkut ja parit sukupuolittain'),
                               figname = None if figname is None else figname+'tyollisyysaste_sinkut')
                self.plot_singles_group(figname = figname) # 2x3 paneelia
                self.plot_parents(figname = figname)       # 1x2 paneelia
            else:
                self.plot_singles(figname = figname)

            print_html('<h2>Työvoima</h2>')
            # pareittain: työvoimaosuus | työlliset ja työvoima, tilajakauma | tilajakauma 60+
            self.plot_pair(lambda ax: self.plot_workforce(ax = ax),lambda ax: self.plot_emp_vs_workforce(ax = ax),
                           titles = ('Työvoimaosuus','Työlliset, työttömät ja eläkeläiset'))
            empstate_ratio = 100*self.episodestats.empstate/self.episodestats.alive
            self.plot_pair(lambda ax: self.plot_states(empstate_ratio,ylabel = self.labels['osuus'],stack = True,ax = ax,
                                                       plot_workforce = True,show_legend = False),
                           lambda ax: self.plot_states(empstate_ratio,ylabel = self.labels['osuus'],start_from = 60,stack = True,ax = ax,
                                                       plot_workforce = False),
                           titles = ('Tilajakauma','Tilajakauma, 60+'))

        print_html('<h2>Osa-aika</h2>')
        if self.version in self.recent_models:
            self.plot_pt_act(figname = figname) # pareittain, sis. plot_parttime_ratio
        elif self.version in self.complex_models:
            self.plot_parttime_ratio(figname = figname)

        print_html('<h2>Työttömyys</h2>')
        self.plot_toe_after_ra() # pari: työssäoloehto | työttömät vanhuuseläkeiän jälkeen

        if self.version in self.complex_models:
            print('Lisäpäivillä on {:.0f} henkilöä'.format(self.count_putki()))

        self.plot_unemp(figname = figname) # pareittain: työttömyysaste | työttömien osuus väestöstä

        if self.version in self.complex_models:
            self.plot_unemp_shares()
            # pari: kassan jäsenet | karenssittomat
            self.plot_pair(lambda ax: self.plot_kassanjasen(fig = ax.figure,ax = ax),
                           lambda ax: self.plot_pinkslip(ax = ax),
                           titles = ('Työttömyyskassan jäsenet','Karenssittomat työttömät'))

        if self.episodestats.save_pop:
            print('Keskikestot käytettyjen ansiosidonnaisten päivärahojen mukaan')
            keskikesto = self.episodestats.comp_unemp_durations()
            df = pd.DataFrame.from_dict(keskikesto,orient = 'index',columns = ['0-6 m','6-12 m','12-18 m','18-24 m','yli 24 m'])
            print(tabulate(df, headers = 'keys', tablefmt = 'psql', floatfmt = ",.2f"))

            print('Keskikestot viimeisimmän työttömyysjakson mukaan')
            keskikesto = self.episodestats.comp_unemp_durations_v2()
            df = pd.DataFrame.from_dict(keskikesto,orient = 'index',columns = ['0-6 m','6-12 m','12-18 m','18-24 m','yli 24 m'])
            print(tabulate(df, headers = 'keys', tablefmt = 'psql', floatfmt = ",.2f"))
            unemp_basis_distrib = self.episodestats.comp_unempbasis_distribs(ansiosid=True,putki=True)
            self.plot_unempbasis_distrib(unemp_basis_distrib,figname = None) # ax = ax[1],


        if self.version in self.complex_models:
            print_html('<h2>Ryhmät</h2>')
            self.plot_outsider()        
            self.plot_group_student()
            ps = self.episodestats.comp_palkkatulo_emp()
            for k in range(len(ps)): # ladatun tiedoston tilamäärä
                if ps[k] > 0:
                    print(f'Tilassa {self.state_name(k)} palkkasumma on {ps[k]:,.2f} e')
            print('Muissa tiloissa palkkasumma on 0 e')

            print_html('<h2>Lapset ja puolisot</h2>')
            self.plot_spouses(figname = figname) # pareittain: puolisoiden osuus | ryhmittäin
            self.plot_children()                 # pareittain
            self.plot_family()                   # pareittain, sis. plot_parents_in_work
            self.plot_kht_by_sex()               # pari: kotihoidontuki sukupuolittain, osuus | lukumäärä
            if self.episodestats.save_pop and False: # älä tulosta
                print_html('<h2>Tekemätön työ</h2>')
                self.plot_tekematon_tyo()
            
        if self.version in self.savings_models:
            print_html('<h2>Säästöt</h2>')
            self.plot_savings()

        print_html('<h2>Tulot</h2>')
        if self.version in self.recent_models:
            self.plot_tulot(with_sal = True) # pareittain, sis. plot_sal
        else:
            self.plot_sal()

        if level>2:
            print_html('<h2>Palkat</h2>')
            self.test_salaries()

        if level>1:
            if self.episodestats.save_pop:
                self.plot_unemp_durations(figname = figname) # otsikko "Työttömyyden kesto", selitykset ja kuviot

        if level>1:
            if self.episodestats.save_pop:
                print_html('<h2>Eläkkeet</h2>')
                self.plot_all_pensions()
            
        print_html('<h2>Työkyvyttömyyseläke</h2>')
        if self.episodestats.save_pop:
            self.plot_disab_lost()
        
        self.plot_disab()

        print_html('<h2>Kuolleet</h2>')
        self.plot_mort()

        maahanmuutto = np.any(getattr(self.episodestats,'popimmigrant',np.zeros(1)) > 0)
        maastamuutto = getattr(self.episodestats,'ABROAD',None) is not None and np.any(getattr(self.episodestats,'stat_abroad',np.zeros(1)) > 0)
        if maahanmuutto or maastamuutto:
            print_html('<h2>Muuttoliike</h2>')
            self.plot_foreign_background(figname = None if figname is None else figname+'ulkomaalaistaustaiset')
            if maastamuutto:
                self.plot_migration(figname = None if figname is None else figname+'muuttoliike')

        if self.version in self.complex_models:
            if level>2:
                print_html('<h2>Verot</h2>')
                self.plot_taxes()
            if level>2:
                print_html('<h2>Kestot</h2>')
                self.plot_ave_stay() # pareittain, sis. plot_career
            if level>1:
                print_html('<h2>Ove</h2>')
                self.plot_ove()
            if level>1:            
                print_html('<h2>Palkan reduktio</h2>')
                self.plot_wage_reduction()
            if level>2:
                print_html('<h2>Hyöty</h2>')
                self.plot_reward()
            if level>1:
                if self.episodestats.save_pop and getattr(self.episodestats,'infostats_pop_prefnoise',None) is not None:
                    print_html('<h2>Työn mieluisuus (prefnoise)</h2>')
                    self.plot_prefnoise(figname = figname)
            if self.episodestats.save_pop and getattr(self.episodestats,'infostats_pop_aitiyspaivaraha',None) is not None:
                print_html('<h2>Äitiysrahat</h2>')
                self.plot_aitiysraha(figname = figname)
            if self.episodestats.save_pop and getattr(self.episodestats,'infostats_pop_sairauspaivaraha',None) is not None:
                print_html('<h2>Sairauspäivärahat</h2>')
                self.plot_svraha(figname = figname)
            if level>3:
                print_html('<h2>Siirtymät</h2>')
                self.plot_alive()
                self.plot_moved()

            if level>2:
                # ilman include_emtr:ää simulaatiossa emtr on pelkkää nollaa ja NaN:ia
                if self.episodestats.save_pop and np.any(np.nan_to_num(self.episodestats.infostats_pop_emtr)):
                    if figname is not None:
                        self.plot_emtr(figname = figname+'_emtr')
                    else:
                        self.plot_emtr()
            
            
    def plot_pt_act(self,figname = None):
        '''
        Työaikavalinnat kahden paneelin kuvioina: osa-aika | kokoaika, ve+osa-aika | ve+kokoaika (työaikajakauma iän mukaan),
        työaikajakauma | osatyön osuus (plot_parttime_ratio, complex_models), osa-aika miehet | naiset
        sekä vertailu työvoimatutkimukseen (plot_tyoaikavertailu).
        '''
        agg_pt,agg_ft,pt,ft,vept,veft,cpt,agg_combi = self.episodestats.comp_ptproportions()

        x = np.linspace(self.min_age,self.max_age,self.n_time)
        def stack(ax,data,labels,title):
            ax.stackplot(x,data[0,:,:].T,labels = labels)
            ax.legend(fontsize = 8)
            ax.set_title(title)
            ax.set_xlabel(self.labels['age'])
        pt_l,ft_l = ['8h','16h','24h'],['32h','40h','48h']
        self.plot_pair(lambda ax: stack(ax,pt,pt_l,'Osa-aika, pt-tila'),
                       lambda ax: stack(ax,ft,ft_l,'Kokoaika, pt-tila'),sharey = True)
        self.plot_pair(lambda ax: stack(ax,vept,pt_l,'Ve+Osa-aika, pt-tila'),
                       lambda ax: stack(ax,veft,ft_l,'Ve+Kokoaika, pt-tila'),sharey = True)

        def combi(ax):
            xb = np.linspace(8,48,6)
            ax.bar(xb,100*agg_combi[0,:],width=7)
            ax.set_xticks([8,16,24,32,40,48])
            ax.set_ylabel(self.labels['osuus'])
            ax.set_xlabel(self.labels['Työaika [h]'])
            ax.set_title('Työaikajakauma, kaikki')
        if self.version in self.complex_models:
            self.plot_pair(combi,lambda ax: self.plot_parttime_ratio(ax = ax),
                           figname = None if figname is None else figname+'osatyoaste_spk')
        else:
            fig,ax = plt.subplots()
            combi(ax)
            plt.show()

        # miehet (1) ja naiset (2) rinnakkain samalla y-asteikolla
        fig,axs = plt.subplots(1,2,figsize = (12,4.5),sharey = True)
        x = np.linspace(8,48,6)
        for ax,(k,nimi) in zip(axs,((1,'miehet'),(2,'naiset'))):
            ax.bar(x,100*agg_combi[k,:],width=7)
            ax.set_title('Osa-aika {}, pt-tila: ka {:.2f}'.format(nimi,float(ma.mean(agg_pt[k,:]))))
            ax.set_xticks([8,16,24,32,40,48])
            ax.set_xlabel(self.labels['Työaika [h]'])
            ax.tick_params(labelleft = True)
        axs[0].set_ylabel(self.labels['osuus'])
        plt.tight_layout()
        plt.show()

        self.plot_tyoaika_lapset(figname = figname)
        self.plot_tyoaikavertailu(figname = figname)

        print('osa-aika','miehet',agg_pt[1,:])
        print('naiset',agg_pt[2,:])
        print('yht',agg_pt[0,:])
        print('kokoaika','miehet',agg_ft[1,:])
        print('naiset',agg_ft[2,:])
        print('yht',agg_ft[0,:])

    def comp_tyoaika_lapset(self) -> dict:
        '''
        Työssä olevien (tilat 1, 8, 9 ja 10) työaikajakauma miehille ja naisille lasten iän mukaan: kaikki, alle 3-vuotiaiden
        ja alle 7-vuotiaiden lasten vanhemmat (alle 7-vuotiaat sisältävät alle 3-vuotiaat). Pariskunnan lapset ovat yhteisiä,
        yksin asuvien lapset ovat naisen kotitaloudessa (comp_parent_masks). Henkilöt painotetaan ryhmäpainoin (get_pop_weights).

        Palauttaa dictin (sukupuoli,ryhmä) -> (jakauma [%] työajoille 8,16,...,48 h, keskityöaika [h], työssä ryhmästä [%])
        tai None, jos yksilötason tietoja ei ole tallennettu.
        '''
        e = self.episodestats
        tarvitaan = ('infostats_pop_pt_act','infostats_pop_children_under3','infostats_pop_children_under7','infostats_pop_puoliso','infostats_group')
        if not getattr(e,'save_pop',False) or any(getattr(e,nimi,None) is None for nimi in tarvitaan):
            return None

        emp = e.popempstate
        paino = e.get_pop_weights()
        # työaikaluokka 0-5: osa-aikatyössä (8,10) 8, 16 ja 24 h, kokoaikatyössä (1,9) 32, 40 ja 48 h; muut -1
        luokka = np.where(np.isin(emp,[8,10]),0,np.where(np.isin(emp,[1,9]),3,-10))+e.infostats_pop_pt_act.astype(int)
        elossa = (emp!=15) & (emp!=18) # ei kuollut eikä ulkomailla
        vanhemmat = {'kaikki': (elossa[:,0::2],elossa[:,1::2])}
        for nimi,ika in (('alle 3-v. lapsia',3),('alle 7-v. lapsia',7)):
            m_yh,n_yh,pari = self.comp_parent_masks(ika)
            vanhemmat[nimi] = (m_yh | pari,n_yh | pari)

        tunnit = np.arange(8,49,8)
        tulos = {}
        for k,sukupuoli in enumerate(('miehet','naiset')):
            lk,w = luokka[:,k::2],paino[:,k::2]
            for nimi,maskit in vanhemmat.items():
                mukana = maskit[k]
                tyossa = mukana & (lk >= 0)
                lkm = np.bincount(lk[tyossa],weights = w[tyossa],minlength = 6)
                n = np.sum(lkm)
                if n > 0:
                    tulos[sukupuoli,nimi] = (100*lkm/n,np.sum(tunnit*lkm)/n,100*n/np.sum(w[mukana],dtype = float))
                else:
                    tulos[sukupuoli,nimi] = (np.full(6,np.nan),np.nan,np.nan)

        return tulos

    def plot_tyoaika_lapset(self,figname = None):
        '''
        Työaikajakauma lasten iän mukaan (comp_tyoaika_lapset): taulukko ja pylväskuvat miehet | naiset, joissa kaikki
        työssä olevat sekä alle 3-vuotiaiden ja alle 7-vuotiaiden lasten vanhemmat.
        '''
        tulos = self.comp_tyoaika_lapset()
        if tulos is None:
            return

        tunnit = np.arange(8,49,8)
        rivit = [f'{h} h' for h in tunnit]+['ka [h]','työssä, % ryhmästä*']
        df = pd.DataFrame({f'{sukupuoli}, {nimi}': np.append(osuus,[ka,tyossa]) for (sukupuoli,nimi),(osuus,ka,tyossa) in tulos.items()},index = rivit)
        print('Työaikajakauma [%] työssä olevista lasten iän mukaan; alle 7-vuotiaat sisältävät alle 3-vuotiaat. * kaikki = 18-100-vuotiaat')
        print(tabulate(df,headers = 'keys',tablefmt = 'psql',floatfmt = ',.1f'))

        fig,axs = plt.subplots(1,2,figsize = (12,4.5),sharey = True)
        ryhmat = ['kaikki','alle 3-v. lapsia','alle 7-v. lapsia']
        for ax,sukupuoli in zip(axs,('miehet','naiset')):
            for i,nimi in enumerate(ryhmat):
                osuus,ka,_ = tulos[sukupuoli,nimi]
                ax.bar(tunnit+2.3*(i-1),osuus,width = 2.3,label = f'{nimi}, ka {ka:.1f} h')
            ax.set_title(f'Työaikajakauma lasten iän mukaan, {sukupuoli}')
            ax.set_xticks(tunnit)
            ax.set_xlabel(self.labels['Työaika [h]'])
            ax.tick_params(labelleft = True)
            ax.legend(fontsize = 8)
        axs[0].set_ylabel('Osuus työssä olevista [%]')
        plt.tight_layout()
        if figname is not None:
            plt.savefig(figname+'tyoaikajakauma_lapset.'+self.figformat,format = self.figformat)
        plt.show()

    def plot_tyoaikavertailu(self,figname = None):
        '''
        Työaikajakauma ja keskityöaika verrattuna työvoimatutkimukseen (empstats.stats_tyoaikajakauma, stats_keskityoaika):
        taulukko ja pylväskuvat miehet | naiset. Mukana kaikki työssä olevat (tilat 1, 8, 9 ja 10).
        Mallin työajat vastaavat tilaston luokkia: 8 ja 16 h = 1-19 h, 24 ja 32 h = 20-34 h, 40 h = 35-40 h, 48 h = yli 40 h.
        '''
        data = self.empstats.stats_tyoaikajakauma()
        ka = self.empstats.stats_keskityoaika()
        luokat = ['1-19 h','20-34 h','35-40 h','yli 40 h']
        act = np.asarray(self.episodestats.infostats_pt_act,dtype = float)
        tunnit = np.arange(8,49,8)

        malli,vertailu = {},{}
        rivit = {luokka: [] for luokka in luokat+['ka, kaikki [h]','ka, kokoaika [h]','ka, osa-aika [h]']}
        for nimi,gset in (('kaikki',[0,1,2,3,4,5]),('miehet',[0,1,2]),('naiset',[3,4,5])):
            lkm = np.concatenate([np.sum(act[:,tilat,:,:][:,:,gset,:],axis = (0,1,2)) for tilat in ([8,10],[1,9])])
            osuus = 100*lkm/max(1,np.sum(lkm))
            malli[nimi] = np.array([osuus[0]+osuus[1],osuus[2]+osuus[3],osuus[4],osuus[5]])
            vertailu[nimi] = np.append(data[nimi][:3],np.sum(data[nimi][3:]))
            keski = [np.sum(tunnit[v]*lkm[v])/max(1,np.sum(lkm[v])) for v in (slice(0,6),slice(3,6),slice(0,3))]
            for rivi,m,d in zip(rivit.values(),list(malli[nimi])+keski,list(vertailu[nimi])+list(ka[nimi])):
                rivi.extend([m,d])

        df = pd.DataFrame.from_dict(rivit,orient = 'index',columns = [f'{n}, {t}' for n in ('kaikki','miehet','naiset') for t in ('malli','data')])
        print('Työaikajakauma [%] ja keskityöaika työssä olevista. Data: työvoimatutkimus (OECD), palkansaajat, '
              f'{data["vuosi"]}; 35-40 ja yli 40 tunnin luokkien raja on arvio')
        print(tabulate(df,headers = 'keys',tablefmt = 'psql',floatfmt = ',.1f'))

        fig,axs = plt.subplots(1,2,figsize = (12,4.5),sharey = True)
        x = np.arange(len(luokat))
        for ax,nimi in zip(axs,('miehet','naiset')):
            ax.bar(x-0.2,malli[nimi],width = 0.4,label = 'malli')
            ax.bar(x+0.2,vertailu[nimi],width = 0.4,label = f'havainto {data["vuosi"]}')
            ax.set_xticks(x)
            ax.set_xticklabels(luokat)
            ax.set_title(f'Työaikajakauma, {nimi}')
            ax.set_xlabel(self.labels['Työaika [h]'])
            ax.tick_params(labelleft = True)
            ax.legend(fontsize = 8)
        axs[0].set_ylabel('Osuus työssä olevista [%]')
        plt.tight_layout()
        if figname is not None:
            plt.savefig(figname+'tyoaikajakauma.'+self.figformat,format = self.figformat)
        plt.show()

    def plot_unemp_after_ra(self,ax = None):
        self.plot_states(self.episodestats.stat_unemp_after_ra,ylabel = 'Unemp after ret.age',stack = False,start_from = 60,end_at = 70,ax = ax)

    def plot_toe_after_ra(self):
        '''Työssäoloehdon pituus tiloittain | työttömät vanhuuseläkeiän jälkeen, kahden paneelin kuviona.'''
        if self.version in self.complex_models:
            self.plot_pair(lambda ax: self.plot_ratiostates(self.episodestats.stat_toe,'työssäolo-ehdon pituus 28 kk aikana [v]',stack = False,show_legend = False,ax = ax),
                           lambda ax: self.plot_unemp_after_ra(ax = ax),
                           titles = ('Työssäoloehto','Työttömät vanhuuseläkeiän jälkeen'))
        else:
            self.plot_unemp_after_ra()

    def plot_disab_lost(self):
        w1,w2,n_tk = self.episodestats.comp_tkstats()
        print(f'Työkyvyttömyyseläkkeisiin menetetty palkkasumma {w1:,.2f} ja työpanoksen arvo {w2:,.2f}')

    def plot_disab(self):
        '''Työkyvyttömyyseläkkeellä olevat sukupuolittain: kaikki iät | 60-67 v, kahden paneelin kuviona.'''
        self.plot_pair(lambda ax: self.plot_group_disab(ax = ax,show_legend = False),
                       lambda ax: self.plot_group_disab(xstart = 60,xend = 67,ax = ax),
                       titles = ('Työkyvyttömyyseläkkeellä','Työkyvyttömyyseläkkeellä, 60-67 v'))

    def plot_mort(self):
        #w1,w2,n_tk = self.episodestats.comp_tkstats()
        self.plot_group_mort()

    def plot_compare_disab_menetys(self):
        w1,wplt = self.episodestats.comp_potential_palkkasumma(grouped = True,full = True,include_kela = False)
        k = 3
        w2 = 2.1*w1[k] # kerroin 2,1 muuttaa palkan työpanoksen arvoksi
        print(f'Tilaan {self.state_name(k)} menetetty palkkasumma {w1[k]:,.2f} ja työpanoksen arvo {w2:,.2f}')
        print(np.mean(wplt[:,k]))

        dw1,dwplt = self.episodestats.comp_potential_disab(include_kela = False)
        w2 = 2.1*dw1 # kerroin 2,1 muuttaa palkan työpanoksen arvoksi
        print(f'Tilaan Disab menetetty tulevan ajan palkkasumma {dw1:,.2f} ja työpanoksen arvo {w2:,.2f}')
        print(np.mean(dwplt))

        plt.plot(dwplt[:],label = '5y')
        plt.plot(wplt[:,k],label = 'pot')
        plt.show()

    def plot_tekematon_tyo(self):
        self.plot_compare_disab_menetys()
        w1,wplt = self.episodestats.comp_potential_palkkasumma(grouped = True,full = True,include_kela = True)
        wplt2 = wplt.copy()
        n_tilat = wplt.shape[1]
        tyotilat = [1,8,9,10]
        tyon_ulkopuoliset = [k for k in range(n_tilat) if k not in tyotilat+[15,self.episodestats.ABROAD]] # ei kuolleita eikä ulkomailla asuvia
        def vain(ar,pidettavat): # nollaa muut kuin pidettävät tilat
            ar[:,[k for k in range(n_tilat) if k not in pidettavat]] = 0
        for k in range(n_tilat):
            if k in (15,self.episodestats.ABROAD):
                continue
            w2 = 2.1*w1[k] # kerroin 2,1 muuttaa palkan työpanoksen arvoksi
            if k in tyon_ulkopuoliset:
                print(f'Tilaan {self.state_name(k)} menetetty palkkasumma {w1[k]:,.2f} ja työpanoksen arvo {w2:,.2f}')
            else:
                print(f'Tilan {self.state_name(k)} palkkasumma {w1[k]:,.2f} ja työpanoksen arvo {w2:,.2f}')

        dw1,dwplt = self.episodestats.comp_potential_disab(include_kela = False)
        w2 = 2.1*dw1 # kerroin 2,1 muuttaa palkan työpanoksen arvoksi
        print(f'Tilaan Disab menetetty tulevan ajan palkkasumma {dw1:,.2f} ja työpanoksen arvo {w2:,.2f}')

        ps = np.sum(w1[tyotilat])
        tpa = 2.1*ps
        nops = np.sum(w1[tyon_ulkopuoliset])
        notpa = 2.1*nops
        print(f'Palkkasumma {ps:,.2f} ja työpanoksen arvo {tpa:,.2f}')
        print(f'Menetetty palkkasumma {nops:,.2f} ja työpanoksen arvo {notpa:,.2f}')
        vain(wplt,tyon_ulkopuoliset)
        self.plot_states(wplt,ylabel = self.labels['Menetetty palkkasumma'],stack = True,ymaxlim = np.max(np.sum(wplt,axis = 1)))
        wplt = wplt/np.sum(wplt,axis = 1,keepdims = True)*100
        self.plot_states(wplt,ylabel = self.labels['Menetetty palkkasumma %'],stack = True)
        vain(wplt,[3,14,17]) # työkyvyttömyys ja sairauspäiväraha (myös ilman työsuhdetta)
        self.plot_states(wplt,ylabel = self.labels['Menetetty palkkasumma %'],stack = True,ymaxlim = np.max(np.nansum(wplt,axis = 1)))
        wplt = wplt/np.sum(wplt,axis = 1,keepdims = True)*100
        self.plot_states(wplt,ylabel = self.labels['Menetetty palkkasumma %'],stack = True)
        vain(wplt2,[0,4,13]) # työttömyys
        self.plot_states(wplt2,ylabel = self.labels['Menetetty palkkasumma'],stack = True,ymaxlim = np.max(np.nansum(wplt2,axis = 1)))
        wplt2 = wplt2/np.sum(wplt2,axis = 1,keepdims = True)*100
        self.plot_states(wplt2,ylabel = self.labels['Menetetty palkkasumma %'],stack = True)

    def plot_all_pensions(self):
        #self.compare_takuu_kansanelake()

        #alivemask = (self.episodestats.popempstate== self.env.get_mortstate()) # pois kuolleet
        alivemask = self.episodestats.get_alivemask()
        kemask = (self.episodestats.infostats_pop_kansanelake<0.1)
        kemask = ma.mask_or(kemask,alivemask)
        temask = (self.episodestats.infostats_pop_kansanelake>0.1) # pois kansaneläkkeen saajat
        temask = ma.mask_or(temask,alivemask) 
        notemask = (self.episodestats.infostats_pop_tyoelake>10.0) # pois kansaneläkkeen saajat
        notemask = ma.mask_or(notemask,alivemask)
        e = self.episodestats
        tl = self.timestep
        ps = self.plot_pension_stats
        self.plot_pensions()
        # kahden paneelin kuviot; jakaumat 65-vuotiaana (tulevat eläkkeet 60-vuotiaana)
        self.plot_pair(lambda ax: ps(e.infostats_pop_paidpension/tl,65,'kokoeläke ilman kuolleita',mask = alivemask,ax = ax),
                       lambda ax: self.plot_pension_time_level(ax = ax))
        self.plot_pair(lambda ax: ps(e.infostats_pop_tyoelake/tl,65,'työeläke',ax = ax),
                       lambda ax: ps(e.infostats_pop_tyoelake/tl,65,'vain työeläke',mask = temask,ax = ax))
        self.plot_pair(lambda ax: ps(e.infostats_paid_tyel_pension/tl,65,'työeläkemaksun vastine',ax = ax),
                       lambda ax: ps(e.infostats_paid_tyel_pension/tl,65,'työeläkemaksun vastine, vain työeläke',mask = temask,ax = ax))
        self.plot_pair(lambda ax: ps(e.infostats_pop_kansanelake/tl,65,'kansanelake kaikki',max_pen = 10_000,plot_ke = True,ax = ax),
                       lambda ax: ps(e.infostats_pop_kansanelake/tl,65,'kansanelake>0',max_pen = 10_000,mask = kemask,plot_ke = True,ax = ax))
        self.plot_pair(lambda ax: ps(e.infostats_pop_kansanelake/tl,65,'kansaneläke, ei työeläkettä',max_pen = 10_000,mask = notemask,plot_ke = True,ax = ax),
                       lambda ax: ps(e.infostats_pop_tyoelake/tl,65,'työeläke, jos kansanelake>0',max_pen = 20_000,mask = kemask,ax = ax))
        if e.save_pop:
            self.plot_pair(lambda ax: ps(e.infostats_pop_pension,60,'tulevat eläkkeet',ax = ax),
                           lambda ax: ps(e.infostats_pop_pension,60,'tulevat eläkkeet, vain elossa',mask = alivemask,ax = ax))
        self.plot_pension_time(level = False)

    def setup_labels(self):
        self.labels = self.lab.get_labels(self.language)
        self.output_labels = self.lab.get_output_labels(self.language)

    def print_migration(self):
        '''
        Muuttoliikkeen yhteenveto: ulkomaalaistaustaisten osuus Suomessa asuvista 18-64-vuotiaista, maahan-, maasta- ja
        paluumuutto vuositasolle skaalattuna, ulkomailla asuvat sekä ulkomaille maksettu työeläke ja sen verot.
        '''
        e = self.episodestats
        start = getattr(e,'popstartage',None)
        if start is not None and np.any(start > self.min_age):
            imm = start > self.min_age
            print('Maahan saapuneita {:.1f} % simuloiduista, saapumisiän ka {:.1f} v'.format(100*np.mean(imm),np.mean(start[imm])))
        if hasattr(e,'comp_immigrant_share') and np.any(getattr(e,'popimmigrant',np.zeros(1)) > 0):
            _,_,osuus = e.comp_immigrant_share(18,64)
            havainto = e.empstats.get_foreign_background_count()
            print('Ulkomaalaistaustaisia {:.1f} % Suomessa asuvista 18-64-vuotiaista (havainto {:.1f} %)'.format(
                100*osuus,100*havainto/e.empstats.comp_demog_agesum(18,64)))
            q_ulk = e.comp_immigrant_counts(e.scale_by_sex(e.gempstate[:,:,:],axis=2),e.resident_states())
            if q_ulk:
                kaikki,tyoikaiset = q_ulk.values()
                print('Ulkomaalaistaustaisia mallissa {:,.0f} henkeä, joista 18-64-vuotiaita {:,.0f} (havainto {:,.0f})'.format(
                    kaikki,tyoikaiset,havainto))
            pq = e.comp_couple_background(18,64) if hasattr(e,'comp_couple_background') else {}
            if pq:
                # toteuma: Tilastokeskus 11w4 (2023, kaikki parit): ulk. puoliso 69 % ulkomaalais- ja 3 % suomalaistaustaisista
                print('Parisuhteessa 18-64-vuotiaista ulkomaalaistaustaisista {:.1f} %, joista puoliso ulkomaalaistaustainen {:.1f} % (2023: 69.2 %)'.format(
                    100*pq['ulk_parisuhteessa'],100*pq['ulk_puoliso_ulk']))
                print('Parisuhteessa 18-64-vuotiaista suomalaistaustaisista {:.1f} %, joista puoliso ulkomaalaistaustainen {:.1f} % (2023: 3.1 %)'.format(
                    100*pq['suom_parisuhteessa'],100*pq['suom_puoliso_ulk']))
        emig = getattr(e,'popemigrated',None)
        if emig is not None and np.any(emig > 0) and hasattr(e,'comp_migration'):
            q = e.comp_migration()
            print('Maastamuuttaneita {:.1f} % simuloiduista, ensimmäisen maastamuuton iän ka {:.1f} v'.format(100*np.mean(emig > 0),np.mean(emig[emig > 0])))
            print('Maahanmuuttajia {:,.0f}, maastamuuttajia {:,.0f} ja paluumuuttajia {:,.0f} henkeä/v; ulkomailla {:,.0f} henkeä'.format(
                q['maahanmuuttajia_v'],q['maastamuuttajia_v'],q['paluumuuttajia_v'],q['ulkomailla_henkea']))
            print('Ulkomaille maksettu työeläke {:,.0f} milj. e/v, siitä verot {:,.0f} milj. e/v (vakaa tila)'.format(
                q['tyoelake_ulkomaille_e_v']/1e6,q['verot_ulkomaille_e_v']/1e6))

    def print_group_weights(self) -> None:
        '''
        Tulostaa, millä painoilla koulutusryhmät on skaalattu väestöön eri ikäluokissa simulointivuonna
        '''
        e = self.episodestats
        if getattr(e,'group_rw',None) is None:
            return
        df = e.comp_group_weight_table()
        print('\nKoulutusryhmien osuudet ikäluokittain vuonna {}, % sukupuolesta (m = miehet, n = naiset; 0 = enintään toinen aste, '
              '1 = ISCED 4-6, 2 = ISCED 7-8)'.format(self.year))
        for sp in 'mn':
            sar = [c for c in df.columns if c[0]==sp]
            print(tabulate(df[sar],headers = 'keys',tablefmt = 'psql',floatfmt = ['']+['.1f','.1f','.2f']*3))

    def comp_foreign_background_by_age(self) -> dict:
        '''
        Suomessa asuvat ulkomaalaistaustaiset (popimmigrant) ikävuosittain väestötasolle skaalattuna sekä havainto.
        Malli: kunkin aika-askeleen Suomessa asuvien määrä (scale_by_sex, tilat resident_states) jaetaan
        ulkomaalaistaustaisiin väestötaulukon (popempstate) osuuden mukaan, ja askeleet summataan ikävuosittain
        (kuten comp_immigrant_counts). Havainto: ulkomaalaistaustaisten osuus simulointivuonna (Rates.get_foreign_background_share_v12,
        iät 18-64) kertaa väestö (empstats.get_demog). Palauttaa iät, lukumäärät ja osuudet; tyhjä ilman taustatietoa.
        '''
        e = self.episodestats
        imm_pop = getattr(e,'popimmigrant',None)
        if not e.save_pop or imm_pop is None or not np.any(imm_pop > 0):
            return {}
        pop = e.popempstate
        resident = (pop != 15) & (pop != e.ABROAD)
        pw = e.get_pop_weights()[:pop.shape[0]] # ryhmien painot iän mukaan
        n_res = np.sum(resident*pw,axis = 1,dtype = float)
        n_imm = np.sum((resident & (imm_pop[None,:pop.shape[1]] > 0))*pw,axis = 1,dtype = float)
        asukkaita = np.sum(e.scale_by_sex(e.gempstate,axis = 2)[:,e.resident_states()],axis = 1)
        n = min(len(n_res),len(asukkaita))
        x = self.min_age+np.arange(n)*self.timestep
        ika = np.floor(x-self.min_age+1e-6).astype(int)
        n_ika = ika.max()+1
        res = np.bincount(ika,weights = asukkaita[:n],minlength = n_ika)
        ulk = np.bincount(ika,weights = (n_imm/np.maximum(1.0,n_res))[:n]*asukkaita[:n],minlength = n_ika)
        out = {'ages': self.min_age+np.arange(n_ika),'count': ulk,'share': ulk/np.maximum(1.0,res)}
        rates = getattr(getattr(self.env,'unwrapped',self.env),'rates',None)
        if rates is not None and hasattr(rates,'get_foreign_background_share_v12'):
            fb = np.asarray(rates.get_foreign_background_share_v12(),dtype = float) # iät 18..
            demog = np.squeeze(e.empstats.get_demog()).astype(float)[:n]
            pop_y = np.bincount(ika,weights = demog*self.timestep,minlength = n_ika) # väestö ikävuosittain
            a0 = int(self.min_age)
            m = min(len(fb),n_ika)
            out['data_ages'] = np.arange(a0,a0+m)
            out['data_share'] = fb[:m]
            out['data_count'] = fb[:m]*pop_y[:m]
        return out

    def plot_foreign_background(self,figname = None):
        '''
        Suomessa asuvat ulkomaalaistaustaiset iän mukaan: lukumäärä ikävuosittain (vasen) ja osuus Suomessa asuvista
        (oikea); malli yhtenäinen viiva, havainto simulointivuonna (18-64 v) katkoviiva.
        '''
        q = self.comp_foreign_background_by_age()
        if not q:
            return
        a = q['ages']
        tyoik = (a >= 18) & (a <= 64)
        malli = np.sum(q['count'][tyoik])
        t_left = 'Ulkomaalaistaustaiset Suomessa, 18-64 v: malli {:,.0f}'.format(malli)
        if 'data_count' in q:
            t_left += ', havainto {:,.0f}'.format(np.sum(q['data_count']))
        t_left = t_left.replace(',',' ')

        def left(ax):
            ax.plot(a,q['count']/1000,label = 'malli')
            if 'data_count' in q:
                ax.plot(q['data_ages'],q['data_count']/1000,'--',label = 'havainto')
            ax.set_xlabel(self.labels['age'])
            ax.set_ylabel('tuhatta henkeä ikävuodessa')
            ax.legend()

        def right(ax):
            ax.plot(a,100*q['share'],label = 'malli')
            if 'data_share' in q:
                ax.plot(q['data_ages'],100*q['data_share'],'--',label = 'havainto')
            ax.set_xlabel(self.labels['age'])
            ax.set_ylabel('osuus Suomessa asuvista [%]')
            ax.legend()

        self.plot_pair(left,right,titles = (t_left,'Ulkomaalaistaustaisten osuus Suomessa asuvista'),figname = figname)

    def plot_migration(self,figname = None):
        '''
        Ulkomailla asuvat ja muuttoliike iän mukaan (v12, muuttoliike päällä).
        Vasen: ulkomailla asuvien osuus elossa olevista (Suomessa tai ulkomailla; maahanmuuttajat vasta saapumisen
        jälkeen), väestötaulukosta myös kanta- ja ulkomaalaistaustaisille erikseen.
        Oikea: maahan-, maasta- ja paluumuutto sekä nettomuutto henkeä/v ikävuotta kohden väestötasolle skaalattuna
        (skaalaus kuten comp_migration: paino demog/alive).
        '''
        e = self.episodestats
        abroad_state = getattr(e,'ABROAD',None)
        if abroad_state is None or not hasattr(e,'stat_abroad'):
            return
        stats = [np.squeeze(getattr(e,k)).astype(float) for k in ('stat_abroad','stat_immigrated','stat_emigrated','stat_returned')]
        if not any(np.any(s > 0) for s in stats):
            return
        ab,imm,emig,ret = stats
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        alive = np.squeeze(e.alive).astype(float)

        def left(ax):
            ax.plot(x[1:],(100*ab/np.maximum(1,alive+ab))[1:],label = 'kaikki')
            if e.save_pop and np.any(getattr(e,'popimmigrant',np.zeros(1)) > 0):
                emp = e.popempstate
                elossa = emp != 15 # ennen saapumista rivit ovat 15
                pw = e.get_pop_weights()[:emp.shape[0]] # ryhmien painot iän mukaan
                ulk = e.popimmigrant[None,:emp.shape[1]] > 0
                for mask,lab in ((~ulk,'kantaväestö'),(ulk,'ulkomaalaistaustaiset')):
                    n = np.sum((elossa & mask)*pw,axis = 1,dtype = float)
                    ax.plot(x[1:],(100*np.sum(((emp == abroad_state) & mask)*pw,axis = 1,dtype = float)/np.maximum(1,n))[1:],label = lab)
            ax.set_xlabel(self.labels['age'])
            ax.set_ylabel('ulkomailla, % elossa olevista')
            ax.legend()

        # virrat ikävuosittain väestötasolle: henkeä/v kustakin ikävuodesta
        scalex = np.squeeze(e.get_scalex())
        scalex[0] = scalex[1]
        ika = np.floor(x-self.min_age+1e-6).astype(int)
        n_ika = ika.max()+1
        yearly = lambda s: np.bincount(ika,weights = s*scalex,minlength = n_ika)/1000
        xa = self.min_age+np.arange(n_ika)+0.5
        q = e.comp_migration() if hasattr(e,'comp_migration') else None

        def right(ax):
            yi,ye,yr = yearly(imm),yearly(emig),yearly(ret)
            ax.plot(xa,yi,label = 'maahanmuutto')
            ax.plot(xa,ye,label = 'maastamuutto')
            ax.plot(xa,yr,label = 'paluumuutto')
            ax.plot(xa,yi+yr-ye,'k--',label = 'nettomuutto')
            ax.axhline(0,color = 'gray',lw = 0.5)
            ax.set_xlabel(self.labels['age'])
            ax.set_ylabel('tuhatta henkeä/v ikävuotta kohden')
            ax.legend()

        t_right = 'Muuttoliike'
        if q is not None:
            t_right = 'Muuttoliike: maahan {:,.0f}, maasta {:,.0f}, paluu {:,.0f} henkeä/v'.format(
                q['maahanmuuttajia_v'],q['maastamuuttajia_v'],q['paluumuuttajia_v']).replace(',',' ')
        t_left = 'Ulkomailla asuvat'
        if q is not None:
            t_left += ': {:,.0f} henkeä'.format(q['ulkomailla_henkea']).replace(',',' ')
        self.plot_pair(left,right,titles = (t_left,t_right),figname = figname)

    def state_ratio_diff(self,cc2) -> np.ndarray:
        '''
        Tilaosuuksien ero (osuuksina, ei %) tähän ajoon verrattuna ajoon cc2. Kapeampi tilataulukko täydennetään nollilla,
        jotta eri tilamäärillä tallennettuja tuloksia (esim. v12 ennen ja jälkeen tilan 19) voi verrata.
        '''
        e1,e2 = self.episodestats,cc2.episodestats
        n = max(e1.empstate.shape[1],e2.empstate.shape[1])
        def osuus(e):
            r = e.empstate/e.alive
            return np.pad(r,((0,0),(0,n-r.shape[1])))
        return osuus(e1)-osuus(e2)

    def state_name(self,k):
        '''Tilan k nimi tulosteisiin (v12: 16 = äitiysvapaa ilman työsuhdetta, 17 = sv-päiväraha ilman työsuhdetta, 18 = ulkomailla, 19 = isyysvapaa ilman työsuhdetta).'''
        names = {0:'työtön, ansiosidonnainen',1:'kokoaikatyö',2:'vanhuuseläke',3:'työkyvyttömyyseläke',4:'työttömyysputki, lisäpäivät',
                 5:'äitiysvapaa',6:'isyysvapaa',7:'kotihoidontuki',8:'ve+osatyö',9:'ve+kokoaikatyö',10:'osatyö',11:'työvoiman ulkopuolella',
                 12:'opiskelija',13:'työmarkkinatuki',14:'sairauspäiväraha',15:'kuollut'}
        e = self.episodestats
        if getattr(e,'motherleave_nonwork_state',None) == 16:
            names[16] = 'äitiysvapaa, ei työsuhdetta'
        elif getattr(e,'working_student_state',None) == 16:
            names[16] = 'työssä oleva opiskelija'
        if getattr(e,'sickleave_nonwork_state',None) == 17:
            names[14] = 'sairauspäiväraha, työsuhde'
            names[17] = 'sairauspäiväraha, ei työsuhdetta'
        if getattr(e,'n_states',0) > 18 and getattr(e,'version',0) == 12:
            names[18] = 'ulkomailla'
        if getattr(e,'fatherleave_nonwork_state',None) == 19:
            names[6] = 'isyysvapaa, työsuhde'
            names[19] = 'isyysvapaa, ei työsuhdetta'
        return f'{k} ({names[k]})' if k in names else str(k)

    def map_age(self,age,start_zero = False):
        if start_zero:
            return int((age)*self.inv_timestep)
        else:
            return int((age-self.min_age)*self.inv_timestep)

    def map_t_to_age(self,t):
        return self.min_age+t/self.inv_timestep

    def episodestats_exit(self):
        plt.close(self.episode_fig)

    def plot_empdistribs(self,emp_distrib):
        fig,ax = plt.subplots()
        ax.set_xlabel(self.labels['työsuhteen pituus [v]'])
        ax.set_ylabel('freq')
        #ax.set_yscale('log')
        max_time = 50
        nn_time = int(np.round((max_time)*self.inv_timestep))+1
        x = np.linspace(0,max_time,nn_time)
        scaled,x2 = histogrammi(emp_distrib,x)
        scaled = scaled/max(1,np.sum(jakauman_painot(emp_distrib)))
        #ax.hist(emp_distrib)
        ax.bar(x2[1:-1],scaled[1:],align = 'center')
        plt.show()
        
    def plot_alive(self):
        '''
        Elossa olevien osuus 18-vuotiaasta (kuolemanvaaroista, ks. comp_cum_mortality; ulkomailla asuvat ja myöhemmin
        saapuvat eivät ole kuolleita).
        '''
        fig,ax = plt.subplots()
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel('Alive [%]')
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        ax.plot(x[1:],(100-self.comp_cum_mortality(list(range(self.n_groups))))[1:])
        plt.show()
        
    def plot_pension_time_level(self,ax = None):
        '''Keskimääräinen työeläke ja kansaneläke iän mukaan 60-70 v.'''
        self.plot_y(self.episodestats.infostats_tyoelake,label = 'työeläke',
            y2 = self.episodestats.infostats_kansanelake,label2 = 'kansaneläke',
            ylabel = 'eläke [e/v]',title = 'Työ- ja kansaneläke iän mukaan',
            start_from = 60,end_at = 70,show_legend = True,ax = ax)

    def plot_pension_time(self,level = True):
        '''
        Eläkemenot vs. tilasto (tuloste) sekä kansaneläke | kansaneläke/työeläke iän mukaan kahden paneelin kuviona.
        level = True piirtää lisäksi erillisen työ- ja kansaneläkkeen tasokuvion (plot_all_pensions parittaa sen muualla).
        '''
        if level:
            self.plot_pension_time_level()

        demog2 = self.empstats.get_demog()
        scalex = demog2/self.episodestats.alive #n_pop
        tyoelake_meno = self.episodestats.infostats_tyoelake*scalex
        kansanelake_meno = self.episodestats.infostats_kansanelake*scalex
        print('työeläkemeno alle 63: {:.2f} vs tilasto {:.2f} M€'.format(np.sum(tyoelake_meno[:self.map_age(63)])/1e6,1_807.1))
        print('työeläkemeno yli 63: {:.2f} vs tilasto {:.2f} M€'.format(np.sum(tyoelake_meno[self.map_age(63):])/1e6,24_227.2))
        print('kansaneläkemeno alle 63: {:.2f} vs tilasto {:.2f} M€'.format(np.sum(kansanelake_meno[:self.map_age(63)])/1e6,679.6))
        print('kansaneläkemeno yli 63: {:.2f} vs tilasto {:.2f} M€'.format(np.sum(kansanelake_meno[self.map_age(63):])/1e6,1_419.9))

        with np.errstate(divide = 'ignore',invalid = 'ignore'):
            suhde = self.episodestats.infostats_kansanelake/self.episodestats.infostats_tyoelake*100
        self.plot_pair(lambda ax: self.plot_y(self.episodestats.infostats_kansanelake,label = 'kansaneläke',
                                              ylabel = 'kansaneläke [e/v]',start_from = 60,end_at = 70,show_legend = True,ax = ax),
                       lambda ax: self.plot_y(suhde,label = 'suhde',ylabel = 'kansaneläke/työeläke [%]',
                                              start_from = 60,end_at = 70,show_legend = True,ax = ax),
                       titles = ('Kansaneläke iän mukaan','Kansaneläke / työeläke'))

    def plot_pension_stats(self,pd,age,label,max_pen = 60_000,mask = None,plot_ke = False,ax = None):
        '''
        Eläkkeiden jakauma iässä age (pystyviiva = keskiarvo; plot_ke: täysi kansaneläke punaisella, puolet pinkillä).
        Jos ax annetaan, piirretään siihen (ei show).
        '''
        noshow = ax is not None
        if ax is None:
            fig,ax = plt.subplots()
        if mask is None:
            pens_distrib = ma.array(pd[self.map_age(age),:])
        else:
            pens_distrib = ma.array(pd[self.map_age(age),:],mask = mask[self.map_age(age),:])
        paino = self.episodestats.get_pop_weights([self.map_age(age)])[0].astype(float)[~ma.getmaskarray(pens_distrib)] # ryhmäpainot
        pens_distrib = pens_distrib.compressed()
        
        ax.set_xlabel('eläke [e/v]')
        ax.set_ylabel('freq')
        x = np.linspace(0,max_pen,51)
        scaled,x2 = np.histogram(pens_distrib,x,weights = paino)
        
        scaled = scaled/max(1,np.sum(paino))
        ax.plot(x2[1:],scaled)
        axvcolor = 'gray'
        lstyle = '--'
        ka = painotettu_keskiarvo(pens_distrib,paino)
        ax.axvline(x = ka,ls = lstyle,color = axvcolor)
        if plot_ke:
            arv = self.env.unwrapped.ben.laske_kansanelake(66,0/12,1,disability = True)*12
            ax.axvline(x = arv,ls = lstyle,color = 'red')
            ax.axvline(x = 0.5*arv,ls = lstyle,color = 'pink')
            
        ax.set_title(f'{label} at age {age}, mean {ka:.0f}')
        if not noshow:
            plt.show()

    def plot_compare_empdistribs(self,emp_distrib,emp_distrib2,label2 = 'vaihtoehto',label1 = ''):
        fig,ax = plt.subplots()
        ax.set_xlabel('työsuhteen pituus [v]')
        ax.set_ylabel(self.labels['probability'])
        ax.set_yscale('log')
        max_time = 50
        nn_time = int(np.round((max_time)*self.inv_timestep))+1
        x = np.linspace(0,max_time,nn_time)
        scaled,x2 = histogrammi(emp_distrib,x)
        scaled = scaled/max(1,np.sum(jakauman_painot(emp_distrib)))
        x = np.linspace(0,max_time,nn_time)
        scaled3,x3 = histogrammi(emp_distrib2,x)
        scaled3 = scaled3/max(1,np.sum(jakauman_painot(emp_distrib2)))

        ax.plot(x3[1:-1],scaled3[1:],label = label1)
        ax.plot(x2[1:-1],scaled[1:],label = label2)
        ax.legend(bbox_to_anchor = (1.05, 1), loc = 2, borderaxespad = 0.)
        plt.show()

    def plot_vlines_unemp(self,point = 0):
        axvcolor = 'gray'
        lstyle = '--'
        plt.axvline(x = 300/(12*21.5),ls = lstyle,color = axvcolor)
        plt.text(310/(12*21.5),point,'300',rotation = 90)
        plt.axvline(x = 400/(12*21.5),ls = lstyle,color = axvcolor)
        plt.text(410/(12*21.5),point,'400',rotation = 90)
        plt.axvline(x = 500/(12*21.5),ls = lstyle,color = axvcolor)
        plt.text(510/(12*21.5),point,'500',rotation = 90)

    def plot_tyolldistribs(self,emp_distrib,tyoll_distrib,tyollistyneet = True,max = 10,figname = None):
        max_time = 55
        nn_time = int(np.round((max_time)*self.inv_timestep))+1
        x = np.linspace(0,max_time,nn_time)
        scaled0,x0 = histogrammi(emp_distrib,x)
        if not tyollistyneet:
            scaled = scaled0
            x2 = x0
        else:
            scaled,x2 = histogrammi(tyoll_distrib,x)
        jaljella = np.cumsum(scaled0[::-1])[::-1] # jäljellä olevien kumulatiivinen summa
        scaled = scaled/jaljella

        fig,ax = plt.subplots()
        ax.set_xlabel(self.labels['työttömyysjakson pituus [v]'])
        if tyollistyneet:
            ax.set_ylabel(self.labels['työllistyneiden osuus'])
            point = 0.5
        else:
            ax.set_ylabel(self.labels['pois siirtyneiden osuus'])
            point = 0.9
        self.plot_vlines_unemp(point)
        ax.plot(x2[1:-1],scaled[1:])
        #ax.bar(x2[1:-1],scaled[1:],align = 'center',width = self.timestep)
        plt.xlim(0,max)
        if figname is not None:
            plt.savefig(figname+'tyollistyneetdistrib.'+self.figformat, format = self.figformat)

        plt.show()

    def plot_unempbasis_distrib(self,basis_distrib1,figname = None,basis_distrib2 = None,label1 = 'LCM 2024',label2 = ' ',ax=None,fig=None,vrt=False):
        '''
        Tulostaa työllistymisaikajakauman
        '''
        max_time = 50
        nn_time = int(np.round((max_time)*self.inv_timestep))+1
        x = np.array([0,500,1000,1500,2000,2500,3000,3500,4000,4500,5000,5500,6000,6500,7000,7500,8000,10000])*12
        scaled1,x1 = histogrammi(basis_distrib1,x)
        scaled1 = scaled1 / np.sum(scaled1)

        y = np.empty((2027,17))
        y[2021] = np.array([0.0,0.0100,0.0800,0.2000,0.2400,0.1900,0.1200,0.0600,0.0400,0.0200,0.0100,0.0100,0.0100,0.0,0.0,0.0,0.0100])
        y[2022] = np.array([0.0,0.0100,0.0800,0.2100,0.2400,0.1800,0.1100,0.0600,0.0400,0.0200,0.0100,0.0100,0.0100,0.0,0.0,0.0,0.0100])
        y[2023] = np.array([0.0,0.0,0.0600,0.1600,0.2200,0.1900,0.1300,0.0800,0.0500,0.0300,0.0200,0.0100,0.0100,0.0100,0.0,0.0,0.0100])
        y[2024] = np.array([0.0,0.0,0.0500,0.1300,0.2100,0.2000,0.1500,0.0900,0.0500,0.0400,0.0200,0.0100,0.0100,0.0100,0.0,0.0,0.0100])

        if basis_distrib2 is not None:
            scaled2,x2 = histogrammi(basis_distrib2,x)

        ax_line = None
        if fig is None: # oma kuva: vasemmalle pylväät, oikealle samat tiedot viivoina
            fig2,axs = plt.subplots(1,2,figsize = (14,5))
            ax,ax_line = axs

        #ax.set_xlabel(self.labels['palkka [v]'])
        w = 12 * 250
        ax.set_xlabel('Salary [e/y]')
        #point = 0.6
        #self.plot_vlines_unemp(point)
        #ax.plot(x1[1:-1],scaled1[1:],label = label1)
        ax.bar(x1[:-1]+0.5*w, scaled1[:],label=label1,width=w)
        #if self.year in y:
        #ax.plot(x[1:],y[2024],label='TYJ')
        ax.bar(x[:-1]-0.5*w, y[2024],label='Data',width=w)
        if basis_distrib2 is not None:
            ax.bar(x2[:-1], scaled2[:],label=label2,width=w)
            #ax.plot(x2[1:-1],scaled2[1:],label = label2)
            ax.legend(frameon=False)
        ax.legend() #bbox_to_anchor = (1.05, 1), loc = 2, borderaxespad = 0.)
        
        ax.set_ylabel(self.labels['osuus'])

        if ax_line is not None:
            keski = 0.5*(x[:-1]+x[1:]) # palkkaluokan keskikohta
            ax_line.plot(keski,scaled1,'o-',label = label1)
            ax_line.plot(keski,y[2024],'s--',label = 'Data')
            if basis_distrib2 is not None:
                ax_line.plot(keski,scaled2,'^-',label = label2)
            ax_line.set_xlabel('Salary [e/y]')
            ax_line.set_ylabel(self.labels['osuus'])
            ax_line.legend()
            plt.tight_layout()

        #plt.xlim(0,max)
        #plt.ylim(0,0.8)
        if figname is not None:
            plt.savefig(figname+'tyolldistribs_v1.'+self.figformat, format = self.figformat)
        if fig is None:
            plt.show()


    def plot_tyolldistribs_both(self,emp_distrib1,tyoll_distrib1,max = 10,figname = None,emp_distrib2 = None,
                                tyoll_distrib2 = None,label1 = '',label2 = ' ',ax=None,fig=None,kyyra=True,
                                kuva1=True,kuva2=True,kuva3=True,kuva4=False):
        '''
        Tulostaa työllistymisaikajakauman
        '''
        max_time = 50
        nn_time = int(np.round((max_time)*self.inv_timestep))+1
        x = np.linspace(0,max_time,nn_time)
        scaled0_1,x0_1 = histogrammi(emp_distrib1,x)
        scaled1 = scaled0_1
        scaled_tyoll1,x2_1 = histogrammi(tyoll_distrib1,x)

        jaljella = np.cumsum(scaled0_1[::-1])[::-1] # jäljellä olevien summa
        scaled1 = scaled0_1/jaljella
        #jaljella_tyoll1 = np.cumsum(scaled0_1[::-1])[::-1] # jäljellä olevien summa

        #print(jaljella)
        #print(scaled0_1)
        #print(scaled_tyoll1)

        scaled_tyoll1 = scaled_tyoll1/jaljella #_tyoll1

        x_kyyra,y_kyyra,x_korpela,y_korpela,x_korpela2,y_korpela2 = self.empstats.get_reempt_data()

        if emp_distrib2 is not None:
            scaled0_2,x0_2 = histogrammi(emp_distrib2,x)
            scaled2 = scaled0_2
            scaled_tyoll2,x2_2 = histogrammi(tyoll_distrib2,x)
            jaljella2 = np.cumsum(scaled0_2[::-1])[::-1] # jäljellä olevien summa
            scaled2 = scaled2/jaljella2
            jaljella_tyoll2 = np.cumsum(scaled0_2[::-1])[::-1] # jäljellä olevien summa
            scaled_tyoll2 = scaled_tyoll2/jaljella_tyoll2
        
        if kuva1:
            if fig is None:
                fig2,ax = plt.subplots()
            ax.set_xlabel(self.labels['työttömyysjakson pituus [v]'])
            point = 0.6
            self.plot_vlines_unemp(point)
            ax.plot(x2_1[1:-1],scaled_tyoll1[1:],label = label1)
            if emp_distrib2 is not None:
                ax.plot(x2_2[1:-1],scaled_tyoll2[1:],label = label2)
                ax.legend(frameon=False)
            #ax.legend(bbox_to_anchor = (1.05, 1), loc = 2, borderaxespad = 0.)
            
            ax.set_ylabel(self.labels['työllistyneiden osuus'])

            plt.xlim(0,max)
            plt.ylim(0,0.8)
            if figname is not None:
                plt.savefig(figname+'tyolldistribs_v1.'+self.figformat, format = self.figformat)
            if fig is None:
                plt.show()

        if kuva2:
            if fig is None:
                fig2,ax = plt.subplots()
            ax.set_xlabel(self.labels['työttömyysjakson pituus [v]'])
            point = 0.6
            self.plot_vlines_unemp(point)
            ax.plot(x2_1[1:-1],scaled1[1:],label = label1)
            if emp_distrib2 is not None:
                ax.plot(x2_2[1:-1],scaled2[1:],label = label2)
                ax.legend(frameon=False)
            #ax.legend(bbox_to_anchor = (1.05, 1), loc = 2, borderaxespad = 0.)
            ax.set_ylabel(self.labels['pois siirtyneiden osuus'])

            plt.xlim(0,max)
            plt.ylim(0,0.8)
            if figname is not None:
                plt.savefig(figname+'tyolldistribs_v2.'+self.figformat, format = self.figformat)

            if kyyra:
                ax.plot(x_kyyra,y_kyyra,'--',label='Kyyrä & Pesola')
                ax.plot(x_korpela,y_korpela,'-.',label='Korpela exit')

            if fig is None:
                plt.show()

        if kuva3:
            if fig is None:
                fig2,ax = plt.subplots()
            ax.set_xlabel(self.labels['työttömyysjakson pituus [v]'])
            point = 0.6
            self.plot_vlines_unemp(point)
            #ax.plot(x2_1[1:-1],scaled1[1:],label = label1)
            ax.plot(x2_1[1:-1],scaled_tyoll1[1:],label = label1)

            ax.legend(frameon=False)
            #ax.legend(bbox_to_anchor = (1.05, 1), loc = 2, borderaxespad = 0.)
            ax.set_ylabel(self.labels['työllistyneiden osuus'])

            if kyyra:
                ax.plot(x_kyyra,y_kyyra,'--',label='Kyyrä & Pesola')
                ax.plot(x_korpela,y_korpela,'-.',label='Korpela')
                ax.plot(x_korpela2,y_korpela2,'-.',label='Korpela job')

            if emp_distrib2 is not None:
                ax.plot(x2_2[1:-1],scaled_tyoll2[1:],label = label2)
                ax.legend(frameon=False)

            plt.xlim(0,max)
            plt.ylim(0,0.8)
            if figname is not None:
                plt.savefig(figname+'tyolldistribs_v3.'+self.figformat, format = self.figformat)
            if fig is None:
                plt.show()

        if kuva4:
            if fig is None:
                fig2,ax = plt.subplots()
            ax.set_xlabel(self.labels['työttömyysjakson pituus [v]'])
            point = 0.6
            self.plot_vlines_unemp(point)
            ax.plot(x2_1[1:-1],scaled_tyoll1[1:],label = label1)            
            ax.plot(x2_1[1:-1],scaled1[1:],label = label2)
            ax.set_ylabel(self.labels['osuus'])

            if kyyra:
                ax.plot(x_kyyra,y_kyyra,'--',label='Kyyrä & Pesola')
                #ax.plot(x_korpela,y_korpela,'-.',label='Korpela exit')
                ax.plot(x_korpela2,y_korpela2,'-.',label='Korpela job')

            ax.legend(frameon=False,loc='lower left')
            plt.xlim(0,max)
            plt.ylim(0,0.8)
            if figname is not None:
                plt.savefig(figname+'tyolldistribs_v4.'+self.figformat, format = self.figformat)
            if fig is None:
                plt.show()      


    def plot_tyolldistribs_both_bu(self,emp_distrib1,tyoll_distrib1,max = 2,emp_distrib2 = None,tyoll_distrib2 = None,label1 = '',label2 = ' 2',kyyra=True):
        '''
        plots proportion of those moved out of unemployment
        '''
        max_time = 4
        nn_time = int(np.round((max_time)*self.inv_timestep))+1
        x = np.linspace(-max_time,0,nn_time)
        scaled0_1,x0_1 = histogrammi(emp_distrib1,x)
        scaled1 = scaled0_1
        scaled_tyoll1,x2_1 = histogrammi(tyoll_distrib1,x)

        jaljella1 = np.cumsum(scaled0_1[::-1])[::-1] # jäljellä olevien summa
        scaled1 = scaled1/jaljella1
        jaljella_tyoll1 = np.cumsum(scaled0_1[::-1])[::-1] # jäljellä olevien summa
        scaled_tyoll1 = scaled_tyoll1/jaljella_tyoll1

        x_kyyra,y_kyyra,x_korpela,y_korpela,x_korpela2,y_korpela2 = self.empstats.get_reempt_data()

        if emp_distrib2 is not None:
            scaled0_2,x0_2 = histogrammi(emp_distrib2,x)
            scaled2 = scaled0_2
            scaled_tyoll,x2_2 = histogrammi(tyoll_distrib,x)

            jaljella2 = np.cumsum(scaled0_2[::-1])[::-1] # jäljellä olevien summa
            scaled2 = scaled2/jaljella2
            jaljella_tyoll2 = np.cumsum(scaled0_2[::-1])[::-1] # jäljellä olevien summa
            scaled_tyoll2 = scaled_tyoll2/jaljella_tyoll2

        fig,ax = plt.subplots()
        ax.set_xlabel('aika ennen ansiopäivärahaoikeuden loppua [v]')
        point = 0.6
        #self.plot_vlines_unemp(point)
        ax.plot(x2_1[1:-1],scaled1[1:],label = 'pois siirtyneiden osuus'+label1)
        ax.plot(x2_1[1:-1],scaled_tyoll1[1:],label = 'työllistyneiden osuus'+label1)

        if emp_distrib2 is not None:
            ax.plot(x2_2[1:-1],scaled2[1:],label = 'pois siirtyneiden osuus'+label2)
            ax.plot(x2_2[1:-1],scaled_tyoll2[1:],label = 'työllistyneiden osuus'+label2)

        ax.legend(bbox_to_anchor = (1.05, 1), loc = 2, borderaxespad = 0.)
        ax.set_ylabel('pois siirtyneiden osuus')


        plt.xlim(-max,0)
        #plt.ylim(0,0.8)
        plt.show()

    def plot_compare_tyolldistribs(self,emp_distrib1,tyoll_distrib1,emp_distrib2,
                tyoll_distrib2,tyollistyneet = True,max = 3,label1 = 'perus',label2 = 'vaihtoehto',
                figname = None,kyyra=True):
        max_time = 50
        nn_time = int(np.round((max_time)*self.inv_timestep))+1
        x = np.linspace(0,max_time,nn_time)

        # data1
        scaled01,x0 = histogrammi(emp_distrib1,x)
        if not tyollistyneet:
            scaled1 = scaled01
            x1 = x0
        else:
            scaled1,x1 = histogrammi(tyoll_distrib1,x)
        jaljella1 = np.cumsum(scaled01[::-1])[::-1] # jäljellä olevien summa
        scaled1 = scaled1/jaljella1

        # data2
        scaled02,x0 = histogrammi(emp_distrib2,x)
        if not tyollistyneet:
            scaled2 = scaled02
            x2 = x0
        else:
            scaled2,x2 = histogrammi(tyoll_distrib2,x)

        x_kyyra,y_kyyra,x_korpela,y_korpela,x_korpela2,y_korpela2 = self.empstats.get_reempt_data()

        jaljella2 = np.cumsum(scaled02[::-1])[::-1] # jäljellä olevien summa
        scaled2 = scaled2/jaljella2

        fig,ax = plt.subplots()
        ax.set_xlabel(self.labels['työttömyysjakson pituus [v]'])
        if tyollistyneet:
            ax.set_ylabel(self.labels['työllistyneiden osuus'])
        else:
            ax.set_ylabel(self.labels['pois siirtyneiden osuus'])
        self.plot_vlines_unemp()
        ax.plot(x2[1:-1],scaled2[1:],label = label2)
        ax.plot(x1[1:-1],scaled1[1:],label = label1)
        #ax.legend(bbox_to_anchor = (1.05, 1), loc = 2, borderaxespad = 0.)
        if kyyra:
            ax.plot(x_kyyra,y_kyyra,'--',label='Kyyrä & Pesola')
            #ax.plot(x_korpela,y_korpela,'-.',label='Korpela exit')
            ax.plot(x_korpela2,y_korpela2,'-.',label='Korpela job')

        ax.legend()
        plt.xlim(0,max)
        plt.gca().set_ylim(bottom = 0)
        if figname is not None:
            plt.savefig(figname+'comp_tyollistyneetdistrib.'+self.figformat, format = self.figformat)

        plt.show()

    def plot_unempdistribs(self,unemp_distrib,max = 2.5,figname = None,miny = None,maxy = None,unemp_distrib2 = None,label1 = '',label2 = '',fig=None,ax=None):
        '''
        plots distribution of unemployment durations
        '''
        if fig is None:
            fig2,ax = plt.subplots()

        max_time = 50
        nn_time = int(np.round((max_time)*self.inv_timestep))+1
        x = np.linspace(0,max_time,nn_time)

        scaled1,xv1 = histogrammi(unemp_distrib,x,density = True)
        density1 = scaled1 * (x[1]-x[0])
        #scaled = scaled/np.sum(unemp_distrib)

        if unemp_distrib2 is not None:
            scaled2,xv2 = histogrammi(unemp_distrib2,x,density = True)
            density2 = scaled2 * (x[1]-x[0])
            #scaled2 = scaled2/np.sum(unemp_distrib2)
        else:
            scaled2 = None

        self.plot_vlines_unemp(0.6)
        ax.set_xlabel(self.labels['unemp duration'])
        ax.set_ylabel(self.labels['probability'])

        ax.plot(xv1[1:-1],density1[1:])
        if unemp_distrib2 is not None:
            ax.plot(xv2[1:-1],density2[1:])

        ax.set_yscale('log')
        plt.xlim(0,max)
        plt.gca().set_ylim(bottom = 0)
        if miny is not None:
            plt.ylim(miny,maxy)
        if figname is not None:
            plt.savefig(figname+'unempdistribs.'+self.figformat, format = self.figformat)

        if fig is None:
            plt.show()
        
    def plot_saldist(self,t = 0,sum = False,all = False,n = 10,bins = 30):
        if all:
            fig,ax = plt.subplots()
            for t in range(1,self.n_time-1,5):
                scaled,x = np.histogram(self.episodestats.infostats_pop_wage[t,:]/self.timestep,bins = bins,weights = self.episodestats.get_pop_weights([t])[0])
                x2 = 0.5*(x[1:]+x[0:-1])
                ax.plot(x2,scaled,label = t)
            plt.legend()
            plt.show()
        else:
            if sum:
                scaled,x = np.histogram(np.sum(self.episodestats.infostats_pop_wage/self.timestep,axis = 0),bins = bins)
                x2 = 0.5*(x[1:]+x[0:-1])
                plt.plot(x2,scaled)
            else:
                fig,ax = plt.subplots()
                for t1 in range(t,t+n,1):
                    scaled,x = np.histogram(self.episodestats.infostats_pop_wage[t1,:]/self.timestep,bins = bins,weights = self.episodestats.get_pop_weights([t1])[0])
                    x2 = 0.5*(x[1:]+x[0:-1])
                    ax.plot(x2,scaled,label = t1)
                plt.legend()
                plt.show()

    def test_salaries(self):
        '''
        Palkat: jakaumat ikävuosittain ja keskipalkat iän mukaan verrattuna havaintoihin. Kuviot piirretään
        pareittain rinnakkain (plot_pair). Vaatii save_pop-datan.
        '''

        def kuva(ax,sal,w,ika,p = None,palkka = None):
            '''Kokoaikatyön vuosipalkan jakauma ikävuonna ika ryhmäpainoilla w; havainto, jos annettu.'''
            ax.hist(sal,bins = 50 if palkka is not None else 100,density = True,weights = w,label = 'malli')
            ave = painotettu_keskiarvo(sal,w)/12
            if palkka is not None:
                palave = np.sum(palkka*p)/12/np.sum(palkka)
                ax.plot(p,palkka/sum(palkka)/(p[1]-p[0]),label = 'havainto')
                ax.set_title('Ikä {}: ka malli {:,.0f} vs havainto {:,.0f} e/kk'.format(ika,ave,palave))
            else:
                ax.set_title('Ikä {}: ka malli {:,.0f} e/kk'.format(ika,ave))
            ax.set_xlabel('palkka [e/v]')
            ax.legend(fontsize = 8)

        def cdf_kuva(sal,w,ika,p,palkka):
            '''Kertymäfunktio lineaarisella | log-log-asteikolla.'''
            pal = np.cumsum(palkka)/np.sum(palkka)
            m_x,m_y = empirical_cdf(sal,painot = w)
            def piirra(ax,loglog):
                f = ax.loglog if loglog else ax.plot
                f(m_x,m_y,label = 'malli')
                f(p,pal,label = 'havainto')
                ax.set_xlabel('palkka [e/v]')
                ax.set_ylabel('kertymä')
                ax.legend(fontsize = 8)
            self.plot_pair(lambda ax: piirra(ax,False),lambda ax: piirra(ax,True),
                           titles = (f'Palkkojen kertymä, ikä {ika}',f'Palkkojen kertymä, ikä {ika} (log-log)'))

        def tyhja(ax):
            ax.axis('off')

        if not self.episodestats.save_pop:
            print('test_salaries: not enough data (save_pop = False)')
            return

        n = self.episodestats.n_pop
        
        # 2018
        if self.year in [2018]:
            palkat_ika_miehet = 12.5*np.array([2039.15,2256.56,2339.01,2489.09,2571.40,2632.58,2718.03,2774.21,2884.89,2987.55,3072.40,3198.48,3283.81,3336.51,3437.30,3483.45,3576.67,3623.00,3731.27,3809.58,3853.66,3995.90,4006.16,4028.60,4104.72,4181.51,4134.13,4157.54,4217.15,4165.21,4141.23,4172.14,4121.26,4127.43,4134.00,4093.10,4065.53,4063.17,4085.31,4071.25,4026.50,4031.17,4047.32,4026.96,4028.39,4163.14,4266.42,4488.40,4201.40,4252.15,4443.96,3316.92,3536.03,3536.03])
            palkat_ika_naiset = 12.5*np.array([2058.55,2166.68,2223.96,2257.10,2284.57,2365.57,2443.64,2548.35,2648.06,2712.89,2768.83,2831.99,2896.76,2946.37,2963.84,2993.79,3040.83,3090.43,3142.91,3159.91,3226.95,3272.29,3270.97,3297.32,3333.42,3362.99,3381.84,3342.78,3345.25,3360.21,3324.67,3322.28,3326.72,3326.06,3314.82,3303.73,3302.65,3246.03,3244.65,3248.04,3223.94,3211.96,3167.00,3156.29,3175.23,3228.67,3388.39,3457.17,3400.23,3293.52,2967.68,2702.05,2528.84,2528.84])
            interpol = False
        elif self.year in [2019]:
            palkat_ika_miehet = 12.5*np.array([2339.01,2489.09,2571.40,2632.58,2718.03,2774.21,2884.89,2987.55,3072.40,3198.48,3283.81,3336.51,3437.30,3483.45,3576.67,3623.00,3731.27,3809.58,3853.66,3995.90,4006.16,4028.60,4104.72,4181.51,4134.13,4157.54,4217.15,4165.21,4141.23,4172.14,4121.26,4127.43,4134.00,4093.10,4065.53,4063.17,4085.31,4071.25,4026.50,4031.17,4047.32,4026.96,4028.39,4163.14,4266.42,4488.40,4201.40,4252.15,4443.96,3316.92,3536.03,3536.03,3536.03,3536.03])
            palkat_ika_naiset = 12.5*np.array([2223.96,2257.10,2284.57,2365.57,2443.64,2548.35,2648.06,2712.89,2768.83,2831.99,2896.76,2946.37,2963.84,2993.79,3040.83,3090.43,3142.91,3159.91,3226.95,3272.29,3270.97,3297.32,3333.42,3362.99,3381.84,3342.78,3345.25,3360.21,3324.67,3322.28,3326.72,3326.06,3314.82,3303.73,3302.65,3246.03,3244.65,3248.04,3223.94,3211.96,3167.00,3156.29,3175.23,3228.67,3388.39,3457.17,3400.23,3293.52,2967.68,2702.05,2528.84,2528.84,2528.84,2528.84])
            interpol = False
        elif self.year in [2020]:
            palkat_ika_miehet = 12.5*np.array([2090.10,2308.40,2346.80,2572.00,2624.90,2701.40,2766.50,2857.20,2967.90,3047.20,3156.70,3263.20,3334.20,3435.00,3556.90,3608.20,3665.50,3766.00,3819.00,3875.40,3957.00,4041.70,4138.00,4204.10,4253.20,4269.10,4323.20,4365.50,4345.50,4344.30,4417.40,4351.20,4315.00,4274.00,4300.90,4270.40,4250.50,4251.80,4223.40,4217.80,4170.30,4222.10,4178.20,4124.20,4208.80,4221.40,4362.80,4223.30,4386.80,4299.30,3844.90,3565.00,3919.70,3161.20]) #,3206.10,3405.60,3315.40,4280.90])
            palkat_ika_naiset = 12.5*np.array([2046.60,2167.40,2304.80,2228.20,2291.90,2373.10,2473.10,2566.50,2682.50,2737.60,2832.80,2881.40,2934.20,2974.10,3042.60,3105.40,3155.90,3220.50,3253.20,3313.10,3373.10,3450.20,3472.80,3557.10,3566.80,3613.20,3667.60,3649.50,3653.90,3582.90,3595.60,3559.00,3550.10,3547.80,3530.30,3543.60,3534.80,3520.40,3511.90,3455.80,3443.00,3432.40,3396.00,3392.40,3368.70,3345.60,3479.20,3524.60,3540.90,3293.00,2903.10,2783.70,2573.50,2798.30]) #,2704.10,3117.20,3341.90
            interpol = False
        elif self.year in [2021]:
            x0 = [18,22.5,27.5,32.5,37.5,42.5,47.5,52.5,57.5,62.5,65]
            y0_men = [2482,2824,3441,3846,4182,4472,4712,4705,4538,4400,4401]
            y0_women = [2482,2824,3441,3846,4182,4472,4712,4705,4538,4400,4401]
            interpol = True
        elif self.year in [2022]:
            x0 = [18,22.5,27.5,32.5,37.5,42.5,47.5,52.5,57.5,62.5,65]
            y0_men = [2482,2824,3441,3846,4182,4472,4712,4705,4538,4400,4401]
            y0_women = [2482,2824,3441,3846,4182,4472,4712,4705,4538,4400,4401]
            interpol = True
        elif self.year in [2023]:
            x0 = [18,22.5,27.5,32.5,37.5,42.5,47.5,52.5,57.5,62.5,65]
            y0_men = [2482,2824,3441,3846,4182,4472,4712,4705,4538,4400,4401]
            y0_women = [2482,2824,3441,3846,4182,4472,4712,4705,4538,4400,4401]
            interpol = True
        elif self.year in [2024]:
            x0 = [18,22.5,27.5,32.5,37.5,42.5,47.5,52.5,57.5,62.5,65]
            y0_men = np.array([2359,2874,3381,3807,4182,4498,4811,4833,4698,4584,4252]) # säännöllisen työajan ansio
            y0_women = np.array([2294,2627,3167,3425,3622,3853,4009,3984,3880,3792,3602])
            #y0_men = [2400,2899,3604,4143,4629,5019,5398,5466,5323,5157,5049]
            #y0_women = [2523,2771,3303,3565,3767,4007,4165,4143,4018,3922,3885]
            interpol = True
        elif self.year in [2025]:
            x0 = [18,22.5,27.5,32.5,37.5,42.5,47.5,52.5,57.5,62.5,65]
            y0_men = [2482,2824,3441,3846,4182,4472,4712,4705,4538,4400,4401]
            y0_women = [2482,2824,3441,3846,4182,4472,4712,4705,4538,4400,4401]
            interpol = True
        elif self.year in [2026,2027,2028]:
            # vuoden 2024 ansiot ansiotasoindeksillä (kuten wages_v2.setup_salaries)
            x0 = [18,22.5,27.5,32.5,37.5,42.5,47.5,52.5,57.5,62.5,65]
            ind = {2026: 1.038, 2027: 1.038*1.030, 2028: 1.038*1.030*1.035}[self.year]
            y0_men = np.array([2359,2874,3381,3807,4182,4498,4811,4833,4698,4584,4252])*1.02596452*ind
            y0_women = np.array([2294,2627,3167,3425,3622,3853,4009,3984,3880,3792,3602])*1.030147418*ind
            interpol = True

        if interpol:
            x = np.arange(self.min_age,72)
            palkat_ika_miehet = np.interp(x,x0,y0_men)*12.5
            palkat_ika_naiset = np.interp(x,x0,y0_women)*12.5
    
        #g_r = [0.77,1.0,1.23]
        data_range = np.arange(self.min_age,self.max_age)

        # palkkajakaumat vuodelta 2018
        if self.year in [2018]:
            p = np.arange(700,17500,100)*12.5
            palkka20 = np.array([10.3,5.6,4.5,14.2,7.1,9.1,22.8,22.1,68.9,160.3,421.6,445.9,501.5,592.2,564.5,531.9,534.4,431.2,373.8,320.3,214.3,151.4,82.3,138.0,55.6,61.5,45.2,19.4,32.9,13.1,9.6,7.4,12.3,12.5,11.5,5.3,2.4,1.6,1.2,1.2,14.1,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0])
            palkka25 = np.array([12.4,11.3,30.2,4.3,28.5,20.3,22.5,23.7,83.3,193.0,407.9,535.0,926.5,1177.1,1540.9,1526.4,1670.2,1898.3,1538.8,1431.5,1267.9,1194.8,1096.3,872.6,701.3,619.0,557.2,465.8,284.3,291.4,197.1,194.4,145.0,116.7,88.7,114.0,56.9,57.3,55.0,25.2,24.4,20.1,25.2,37.3,41.4,22.6,14.1,9.4,6.3,7.5,8.1,9.0,4.0,3.4,5.4,4.1,5.2,1.0,2.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0])
            palkka30 = np.array([1.0,2.0,3.0,8.5,12.1,22.9,15.8,21.8,52.3,98.2,295.3,392.8,646.7,951.4,1240.5,1364.5,1486.1,1965.2,1908.9,1729.5,1584.8,1460.6,1391.6,1551.9,1287.6,1379.0,1205.6,1003.6,1051.6,769.9,680.5,601.2,552.0,548.3,404.5,371.0,332.7,250.0,278.2,202.2,204.4,149.8,176.7,149.0,119.6,76.8,71.4,56.3,75.9,76.8,58.2,50.2,46.8,48.9,30.1,32.2,28.8,31.1,45.5,41.2,36.5,18.1,11.6,8.5,10.2,4.3,13.5,12.3,4.9,13.9,5.4,5.9,7.4,14.1,9.6,8.4,11.5,0.0,3.3,9.0,5.2,5.0,3.1,7.4,2.0,4.0,4.1,14.0,2.0,3.0,1.0,0.0,6.2,2.0,1.2,2.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0])
            palkka50 = np.array([2.0,3.1,2.4,3.9,1.0,1.0,11.4,30.1,29.3,34.3,231.9,341.9,514.4,724.0,1076.8,1345.2,1703.0,1545.8,1704.0,1856.1,1805.4,1608.1,1450.0,1391.4,1338.5,1173.2,1186.3,1024.8,1105.6,963.0,953.0,893.7,899.8,879.5,857.0,681.5,650.5,579.2,676.8,498.0,477.5,444.3,409.1,429.0,340.5,297.2,243.1,322.5,297.5,254.1,213.1,249.3,212.1,212.8,164.4,149.3,158.6,157.4,154.1,112.7,93.4,108.4,87.3,86.7,82.0,115.9,66.9,84.2,61.4,43.7,58.1,40.9,73.9,50.0,51.6,25.7,43.2,48.2,43.0,32.6,21.6,22.4,36.3,28.3,19.4,21.1,21.9,21.5,19.2,15.8,22.6,9.3,14.0,22.4,14.0,13.0,11.9,18.7,7.3,21.6,9.5,11.2,12.0,18.2,12.9,2.2,10.7,6.1,11.7,7.6,1.0,4.7,8.5,6.4,3.3,4.6,1.2,3.7,5.8,1.0,1.0,1.0,1.0,3.2,1.2,3.1,2.2,2.3,2.1,1.1,2.0,2.1,2.2,4.6,2.2,1.0,1.0,1.0,0.0,3.0,1.2,0.0,8.2,3.0,1.0,1.0,2.1,1.2,3.2,1.0,5.2,1.1,5.2,1.0,1.2,2.3,1.0,3.1,1.0,1.0,1.1,1.6,1.1,1.1,1.0,1.0,1.0,1.0])
        else: # 2018
            p = np.arange(700,17500,100)*12.5
            palkka20 = np.array([10.3,5.6,4.5,14.2,7.1,9.1,22.8,22.1,68.9,160.3,421.6,445.9,501.5,592.2,564.5,531.9,534.4,431.2,373.8,320.3,214.3,151.4,82.3,138.0,55.6,61.5,45.2,19.4,32.9,13.1,9.6,7.4,12.3,12.5,11.5,5.3,2.4,1.6,1.2,1.2,14.1,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0])
            palkka25 = np.array([12.4,11.3,30.2,4.3,28.5,20.3,22.5,23.7,83.3,193.0,407.9,535.0,926.5,1177.1,1540.9,1526.4,1670.2,1898.3,1538.8,1431.5,1267.9,1194.8,1096.3,872.6,701.3,619.0,557.2,465.8,284.3,291.4,197.1,194.4,145.0,116.7,88.7,114.0,56.9,57.3,55.0,25.2,24.4,20.1,25.2,37.3,41.4,22.6,14.1,9.4,6.3,7.5,8.1,9.0,4.0,3.4,5.4,4.1,5.2,1.0,2.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0])
            palkka30 = np.array([1.0,2.0,3.0,8.5,12.1,22.9,15.8,21.8,52.3,98.2,295.3,392.8,646.7,951.4,1240.5,1364.5,1486.1,1965.2,1908.9,1729.5,1584.8,1460.6,1391.6,1551.9,1287.6,1379.0,1205.6,1003.6,1051.6,769.9,680.5,601.2,552.0,548.3,404.5,371.0,332.7,250.0,278.2,202.2,204.4,149.8,176.7,149.0,119.6,76.8,71.4,56.3,75.9,76.8,58.2,50.2,46.8,48.9,30.1,32.2,28.8,31.1,45.5,41.2,36.5,18.1,11.6,8.5,10.2,4.3,13.5,12.3,4.9,13.9,5.4,5.9,7.4,14.1,9.6,8.4,11.5,0.0,3.3,9.0,5.2,5.0,3.1,7.4,2.0,4.0,4.1,14.0,2.0,3.0,1.0,0.0,6.2,2.0,1.2,2.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0])
            palkka50 = np.array([2.0,3.1,2.4,3.9,1.0,1.0,11.4,30.1,29.3,34.3,231.9,341.9,514.4,724.0,1076.8,1345.2,1703.0,1545.8,1704.0,1856.1,1805.4,1608.1,1450.0,1391.4,1338.5,1173.2,1186.3,1024.8,1105.6,963.0,953.0,893.7,899.8,879.5,857.0,681.5,650.5,579.2,676.8,498.0,477.5,444.3,409.1,429.0,340.5,297.2,243.1,322.5,297.5,254.1,213.1,249.3,212.1,212.8,164.4,149.3,158.6,157.4,154.1,112.7,93.4,108.4,87.3,86.7,82.0,115.9,66.9,84.2,61.4,43.7,58.1,40.9,73.9,50.0,51.6,25.7,43.2,48.2,43.0,32.6,21.6,22.4,36.3,28.3,19.4,21.1,21.9,21.5,19.2,15.8,22.6,9.3,14.0,22.4,14.0,13.0,11.9,18.7,7.3,21.6,9.5,11.2,12.0,18.2,12.9,2.2,10.7,6.1,11.7,7.6,1.0,4.7,8.5,6.4,3.3,4.6,1.2,3.7,5.8,1.0,1.0,1.0,1.0,3.2,1.2,3.1,2.2,2.3,2.1,1.1,2.0,2.1,2.2,4.6,2.2,1.0,1.0,1.0,0.0,3.0,1.2,0.0,8.2,3.0,1.0,1.0,2.1,1.2,3.2,1.0,5.2,1.1,5.2,1.0,1.2,2.3,1.0,3.1,1.0,1.0,1.1,1.6,1.1,1.1,1.0,1.0,1.0,1.0])

        e = self.episodestats
        pw = e.get_pop_weights().astype(float) # ryhmäpainot (aika,henkilö)

        def otos(ika,tilat):
            '''Tiloissa tilat olevien vuosipalkat iässä ika ja henkilöiden ryhmäpainot.'''
            t = self.map_age(ika)
            m = np.isin(e.popempstate[t],tilat)
            return np.asarray(e.infostats_pop_wage[t,m],dtype = float)/self.timestep,pw[t,m]

        sal20,w20 = otos(20,[1])
        sal25,w25 = otos(25,[1])
        sal30,w30 = otos(30,[1])
        sal40_v,w40 = otos(40,[1])
        sal50,w50 = otos(50,[1])
        sal60,w60 = otos(60,[1])
        sal65,w65 = otos(65,[1,9])

        # kokoaikatyössä olevien keskipalkka iän mukaan
        kokoaika = np.isin(e.popempstate[:self.n_time-2],[1,9])*pw[:self.n_time-2]
        salx = np.zeros((self.n_time+2,1))
        nx = np.sum(kokoaika,axis = 1)
        salx[:self.n_time-2,0] = np.sum(kokoaika*e.infostats_pop_wage[:self.n_time-2],axis = 1)/self.timestep/np.where(nx>0,nx,1.0)

        alivemask = self.episodestats.get_alivemask() 
        wdata = ma.array(self.episodestats.infostats_pop_wage/self.timestep,mask = alivemask) # vuositasolle kuten salx

        workmask = (self.episodestats.popempstate== 2) # ei vanhuuseläkkeellä
        workmask = ma.mask_or(workmask,self.episodestats.popempstate== 15) # ja ei kuollut
        workmask = ma.mask_or(workmask,self.episodestats.popempstate== 18) # ja ei ulkomailla (v12, maastamuutto)
        workmask = ma.mask_or(workmask,self.episodestats.popempstate== 3) # ja ei tk
        wdata2 = ma.array(self.episodestats.infostats_pop_wage/self.timestep,mask = workmask)
            
        # kertymäfunktiot: lineaarinen | log-log
        cdf_kuva(sal20,w20,20,p,palkka20)
        cdf_kuva(sal25,w25,25,p,palkka25)
        cdf_kuva(sal30,w30,30,p,palkka30)
        cdf_kuva(sal50,w50,50,p,palkka50)

        # jakaumat pareittain (40, 60 ja 65: ei havaintoa)
        jakaumat = [(sal20,w20,20,p,palkka20),(sal25,w25,25,p,palkka25),(sal30,w30,30,p,palkka30),(sal40_v,w40,40),
                    (sal50,w50,50,p,palkka50),(sal60,w60,60),(sal65,w65,65)]
        for k in range(0,len(jakaumat),2):
            vasen = jakaumat[k]
            oikea = jakaumat[k+1] if k+1 < len(jakaumat) else None
            self.plot_pair(lambda ax,a = vasen: kuva(ax,*a),
                           (lambda ax,a = oikea: kuva(ax,*a)) if oikea is not None else tyhja)

        data_range = np.arange(self.min_age,self.max_age+1)
        data_range_72 = np.arange(self.min_age,72)
        ika = self.labels['age']
        palkka_yl = 'palkka [e/v]'

        def deco(f,ylabel = palkka_yl,ulos = False):
            '''Akselien nimet ja legenda paneeliin (ulos: legenda paneelin oikealle puolelle).'''
            def g(ax):
                f(ax)
                ax.set_xlabel(ika)
                ax.set_ylabel(ylabel)
                if ulos:
                    ax.legend(bbox_to_anchor = (1.02, 1), loc = 2, borderaxespad = 0.,fontsize = 8)
                else:
                    ax.legend(fontsize = 8)
            return g

        # Lähtötiedot: ympäristön palkkaprofiilit ryhmittäin (Wages_v3: palkkaprosessin odotusarvo iän mukaan,
        # säännöllisen työajan eli 40 h:n palkka). Mallin maksettu palkka sisältää työaikavalinnan (kokoaikatyössä
        # 32/40/48 h) ja wage reductionin, joten vertailuun lasketaan myös 40 h:n palkka = maksettu / työaikakerroin.
        envu = getattr(self.env,'unwrapped',self.env)
        wages = getattr(envu,'wages_main',None)
        prof = None
        if wages is not None and getattr(wages,'year',None) == self.year and np.ndim(getattr(wages,'palkat_ika_miehet',None)) == 2:
            prof = np.vstack([wages.palkat_ika_miehet,wages.palkat_ika_naiset]) # (6, aika), ryhmät 0-5
        tilat = [1,9] # kokoaikatyö, vanhuuseläke + kokoaikatyö (kuten yllä)
        T = salx.shape[0]
        nt = min(T,e.popempstate.shape[0])
        x_t = self.min_age+np.arange(T)*self.timestep
        S = e.popempstate[:nt]
        mask = np.isin(S,tilat)
        G = e.infostats_group[:,0].astype(int)
        Wy = e.infostats_pop_wage[:nt]/self.timestep
        pt_act = getattr(e,'infostats_pop_pt_act',None)
        pta = getattr(envu,'parttime_actions',None)
        if pt_act is not None and pta is not None:
            h = pta[np.clip(S,0,pta.shape[0]-1),np.clip(pt_act[:nt].astype(int),0,pta.shape[1]-1)]
            W40 = np.where(mask & (h > 0),Wy/np.where(h > 0,h,1.0),0.0)
        else:
            W40 = None
        n_g = np.zeros((T,self.n_groups))
        sal40 = np.full((T,self.n_groups),np.nan)
        salpaid = np.full((T,self.n_groups),np.nan)
        for g in range(self.n_groups):
            mg = mask & (G[None,:] == g)
            n_g[:nt,g] = np.sum(mg,axis = 1)
            with np.errstate(divide = 'ignore',invalid = 'ignore'):
                salpaid[:nt,g] = np.sum(np.where(mg,Wy,0.0),axis = 1)/n_g[:nt,g]
                if W40 is not None:
                    sal40[:nt,g] = np.sum(np.where(mg,W40,0.0),axis = 1)/n_g[:nt,g]
        rw_g = np.ones((T,self.n_groups)) # ryhmien painot
        rw_g[:nt] = e.get_group_rw()[:nt]
        min_n = 20 # pienemmät solut jätetään piirtämättä
        salpaid[(n_g < min_n) | ~(salpaid > 0)] = np.nan # 18,0-vuotiaiden ensimmäisellä jaksolla palkka on 0
        sal40[(n_g < min_n) | ~(sal40 > 0)] = np.nan
        prof_t = None
        if prof is not None:
            prof_t = np.full((T,self.n_groups),np.nan)
            k = min(T,prof.shape[1])
            prof_t[:k,:] = prof[:,:k].T
            prof_t[n_g < min_n] = np.nan

        def painotettu(y,gs):
            '''Ryhmien arvojen keskiarvo painotettuna kunkin iän työllisten ryhmärakenteella.'''
            n = n_g[:,gs]*rw_g[:,gs]
            with np.errstate(divide = 'ignore',invalid = 'ignore'):
                return np.nansum(np.nan_to_num(y[:,gs])*n,axis = 1)/np.where(np.sum(n_g[:,gs],axis = 1) >= min_n,np.sum(n,axis = 1),np.nan)
        vanha_havainto = not interpol # 2018-2020 havaittu ikäprofiili; myöhemmille vuosille vain paikkadata

        # keskipalkka: kaikki | sukupuolittain
        def keskipalkka(ax):
            ax.plot(data_range,ma.average(wdata[::4,:],axis = 1,weights = pw[::4,:]),label = 'malli, elossa')
            ax.plot(data_range,ma.average(wdata2[::4,:],axis = 1,weights = pw[::4,:]),label = 'malli, ei eläkkeellä')
            ax.plot(data_range,salx[::4],label = 'malli, kokoaikatyössä')
            if W40 is not None:
                ax.plot(x_t,painotettu(sal40,list(range(self.n_groups))),label = 'malli, kokoaikatyössä, 40 h')
            if prof_t is not None:
                ax.plot(x_t,painotettu(prof_t,list(range(self.n_groups))),'k:',lw = 2,label = 'lähtötieto (40 h)')
            if vanha_havainto or prof_t is None:
                ax.plot(data_range_72,0.5*palkat_ika_miehet+0.5*palkat_ika_naiset,label = 'havainto')
        def sukupuolittain(ax):
            for nimi,gs,c in (('miehet',[0,1,2],'C0'),('naiset',[3,4,5],'C1')):
                ax.plot(x_t,painotettu(salpaid,gs),color = c,ls = '--',label = f'malli, {nimi}, maksettu')
                if W40 is not None:
                    ax.plot(x_t,painotettu(sal40,gs),color = c,label = f'malli, {nimi}, 40 h')
                if prof_t is not None:
                    ax.plot(x_t,painotettu(prof_t,gs),color = c,ls = ':',lw = 2,label = f'lähtötieto, {nimi}')
            if vanha_havainto or prof_t is None:
                ax.plot(data_range_72,palkat_ika_miehet,label = 'havainto, miehet')
                ax.plot(data_range_72,palkat_ika_naiset,label = 'havainto, naiset')
        self.plot_pair(deco(keskipalkka),deco(sukupuolittain),
                       titles = ('Keskipalkka','Kokoaikatyön keskipalkka sukupuolittain (lähtötieto työllisten ryhmärakenteella)'))

        # kokoaikatyön palkka ryhmittäin: miehet | naiset; väri = ryhmä, -- maksettu, - 40 h, : lähtötieto
        def ryhmat(g0,data,nimi):
            def f(ax):
                for k,g in enumerate(range(g0,g0+3)):
                    c = f'C{k}'
                    ax.plot(x_t,salpaid[:,g],color = c,ls = '--',lw = 1,label = f'ryhmä {k}, maksettu')
                    if W40 is not None:
                        ax.plot(x_t,sal40[:,g],color = c,label = f'ryhmä {k}, 40 h')
                    if prof_t is not None:
                        ax.plot(x_t,prof_t[:,g],color = c,ls = ':',lw = 2,label = f'ryhmä {k}, lähtötieto')
                if vanha_havainto or prof_t is None:
                    ax.plot(data_range_72,data,'k',label = 'havainto, '+nimi)
            return f
        self.plot_pair(deco(ryhmat(0,palkat_ika_miehet,'miehet'),ulos = True),deco(ryhmat(3,palkat_ika_naiset,'naiset'),ulos = True),
                       titles = ('Miehet ryhmittäin, kokoaikatyö','Naiset ryhmittäin, kokoaikatyö'),sharey = True)

        x,m1,m2,w1,w2 = self.empstats.stat_wageratio()
        # map_ratios täyttää ikäalueen ulkopuolen nollilla, jolloin viiva palaisi origoon: vain havaintoiät
        ok = (np.asarray(x) > 0) & (np.asarray(m1) > 0)
        x,m1,m2,w1,w2 = (np.asarray(v)[ok] for v in (x,m1,m2,w1,w2))
        wg = sal40 if W40 is not None else salpaid # 40 h:n palkka, jos työaikatieto on tallennettu
        wg_nimi = '40 h' if W40 is not None else 'maksettu'

        with np.errstate(divide = 'ignore',invalid = 'ignore'):
            # malli suhteessa lähtötietoon ryhmittäin: miehet | naiset (1 = täsmälleen lähtötieto)
            if prof_t is not None:
                def suhde_lahtoon(g0):
                    def f(ax):
                        for k,g in enumerate(range(g0,g0+3)):
                            c = f'C{k}'
                            ax.plot(x_t,salpaid[:,g]/prof_t[:,g],color = c,ls = '--',lw = 1,label = f'ryhmä {k}, maksettu')
                            if W40 is not None:
                                ax.plot(x_t,sal40[:,g]/prof_t[:,g],color = c,label = f'ryhmä {k}, 40 h')
                        ax.axhline(1,color = 'gray',lw = 0.5)
                    return f
                self.plot_pair(deco(suhde_lahtoon(0),ylabel = 'malli / lähtötieto'),deco(suhde_lahtoon(3),ylabel = 'malli / lähtötieto'),
                               titles = ('Malli suhteessa lähtötietoon, miehet','Malli suhteessa lähtötietoon, naiset'),sharey = True)

            # ryhmien palkkasuhteet low/mid ja high/mid: miehet | naiset
            def suhteet(g0,d1,d2,nimi):
                def f(ax):
                    ax.plot(x_t,wg[:,g0]/wg[:,g0+1],color = 'C0',ls = '--',label = f'malli ({wg_nimi}), low/mid')
                    ax.plot(x_t,wg[:,g0+2]/wg[:,g0+1],color = 'C1',ls = '--',label = f'malli ({wg_nimi}), high/mid')
                    if prof_t is not None:
                        ax.plot(x_t,prof_t[:,g0]/prof_t[:,g0+1],color = 'C0',ls = ':',lw = 2,label = 'lähtötieto, low/mid')
                        ax.plot(x_t,prof_t[:,g0+2]/prof_t[:,g0+1],color = 'C1',ls = ':',lw = 2,label = 'lähtötieto, high/mid')
                    ax.plot(x,d1,color = 'C0',label = f'havainto, {nimi} low/mid')
                    ax.plot(x,d2,color = 'C1',label = f'havainto, {nimi} high/mid')
                return f
            self.plot_pair(deco(suhteet(0,m1,m2,'miehet'),ylabel = 'suhde'),deco(suhteet(3,w1,w2,'naiset'),ylabel = 'suhde'),
                           titles = ('Palkkasuhteet, miehet','Palkkasuhteet, naiset'),sharey = True)

            # ikäkehitys suhteessa 25-vuotiaan palkkaan (nuorimmissa ikäryhmissä korkeasti koulutettuja on vähän): miehet | naiset
            ref_ika = 25
            r = self.map_age(ref_ika)
            def ikakehitys(g0):
                def f(ax):
                    for k,g in enumerate(range(g0,g0+3)):
                        c = f'C{k}'
                        ax.plot(x_t,wg[:,g]/np.nanmean(wg[r:r+4,g]),color = c,label = f'ryhmä {k}, malli ({wg_nimi})')
                        if prof is not None:
                            ax.plot(x_t,prof_t[:,g]/np.mean(prof[g,r:r+4]),color = c,ls = ':',lw = 2,label = f'ryhmä {k}, lähtötieto')
                    ax.axhline(1,color = 'gray',lw = 0.5)
                return f
            yl = f'suhde {ref_ika}-vuotiaan palkkaan'
            self.plot_pair(deco(ikakehitys(0),ylabel = yl),deco(ikakehitys(3),ylabel = yl),
                           titles = ('Ikäkehitys, miehet','Ikäkehitys, naiset'),sharey = True)

    def test_tail(self):
        from scipy.stats import pareto
        n = self.episodestats.n_pop
        
        data_range = np.arange(self.min_age,self.max_age)
        minwage = 78_400

        salx = np.zeros((self.episodestats.n_pop*self.n_time,1))
        saln = 0
        painot = np.zeros((self.episodestats.n_pop*self.n_time,1))
        rw = self.episodestats.get_group_rw()
        salgx = np.zeros((self.n_groups,self.episodestats.n_pop*self.n_time))
        salgn = np.zeros(self.n_groups,dtype = int)
        for k in range(self.episodestats.n_pop):
            for t in range(self.n_time-2):
                wage = self.episodestats.infostats_pop_wage[t,k]
                if self.episodestats.popempstate[t,k] in {1} and wage>minwage: # 9,8,10
                    salx[saln] = wage
                    painot[saln] = rw[t,int(self.episodestats.infostats_group[k,0])]
                    saln += 1
                    g = int(self.episodestats.infostats_group[k,0])
                    m = int(salgn[g])
                    salgx[g,m] = wage
                    salgn[g] += 1

        a = 2.95
        mm = a*minwage/(a-1)
        fig,ax = plt.subplots()
        pscale = minwage**(-(a/(a+1)))
        count, bins, _ = ax.hist(salx[:saln,0], 200, density = True,log = True,weights = painot[:saln,0])
        px = np.linspace(minwage,1_000_000,200)
        rv = pareto(a)
#        vals = rv.pdf(px*pscale)
        vals = rv.pdf(px/minwage)
        ax.plot(px,vals, linewidth = 1, color = 'r')
        med = (rv.median())*minwage
        med_data = painotettu_mediaani(salx[:saln],painot[:saln])
        ax.set_xlim([0,1_000_000])
        plt.title(f'pareto {med:.0f} data {med_data:.0f}')
        plt.show()
        
        rv = pareto(a)
        fig,ax = plt.subplots()
        r = (rv.rvs(size = 1_000))*minwage
        count, bins, _ = ax.hist(r, 200, density = True,log = True)
        px = np.linspace(minwage,1_000_000,200)
        vals = rv.pdf(px/minwage)
        ax.plot(px,vals, linewidth = 1, color = 'r')
        ax.set_xlim([0,1_000_000])
        med = (rv.median())*minwage
        med_data = np.median(r)
        plt.title(f'pareto {med:.0f} data {med_data:.0f}')
        plt.show()
        
    def plot_rewdist(self,t = 0,sum = False,all = False):
        if all:
            fig,ax = plt.subplots()
            for t in range(1,self.n_time-1,5):
                scaled,x = np.histogram(self.episodestats.poprewstate[t,:],weights = self.episodestats.get_pop_weights([t])[0])
                x2 = 0.5*(x[1:]+x[0:-1])
                ax.plot(x2,scaled,label = t)
            plt.legend()
            plt.show()
        else:
            if sum:
                scaled,x = np.histogram(np.sum(self.episodestats.poprewstate,axis = 0))
                x2 = 0.5*(x[1:]+x[0:-1])
                plt.plot(x2,scaled)
            else:
                fig,ax = plt.subplots()
                for t in range(t,t+10,1):
                    scaled,x = np.histogram(self.episodestats.poprewstate[t,:],weights = self.episodestats.get_pop_weights([t])[0])
                    x2 = 0.5*(x[1:]+x[0:-1])
                    ax.plot(x2,scaled,label = t)
                plt.legend()
                plt.show()

    def setup_group_weights(self):
        '''
        Ryhmien osuudet sukupuolittain (miehet, naiset) samasta lähteestä kuin ympäristössä
        '''
        self.group_weights = np.asarray(self.episodestats.env.unwrapped.group_weights)
        return self.group_weights

    def plot_active_sby_group(self):
        fig,ax = plt.subplots()

        self.group_weights = self.setup_group_weights()
        wgwomen = self.group_weights[1,:]
        wgmen = self.group_weights[0,:]
        plt.plot(self.episodestats.gempstate[:,1,0]/wgmen[0],label='group 0')
        plt.plot(self.episodestats.gempstate[:,1,1]/wgmen[1],label='group 1')
        plt.plot(self.episodestats.gempstate[:,1,2]/wgmen[2],label='group 2')
        plt.legend()
        plt.title('actives in groups men')
        plt.show()
        fig,ax = plt.subplots()
        plt.plot(self.episodestats.gempstate[:,1,3]/wgwomen[0],label='group 3')
        plt.plot(self.episodestats.gempstate[:,1,4]/wgwomen[1],label='group 4')
        plt.plot(self.episodestats.gempstate[:,1,5]/wgwomen[2],label='group 5')
        plt.legend()
        plt.title('actives in groups women')
        plt.show()

    def plot_unempdistribs_bu(self,unemp_distrib,max = 2.5,unemp_distrib2 = None,label1 = '',label2 = ''):
        max_time = 50
        nn_time = int(np.round((max_time)*self.inv_timestep))+1
        x = np.linspace(-max_time,0,nn_time)

        scaled1,xv1 = histogrammi(unemp_distrib,x,density = True)
        density1 = scaled1 * (x[1]-x[0])

        if unemp_distrib2 is not None:
            scaled2,xv2 = histogrammi(unemp_distrib2,x,density = True)
            density2 = scaled2 * (x[1]-x[0])
            
        fig,ax = plt.subplots()
        ax.set_xlabel(self.labels['unemp duration'])
        ax.set_ylabel(self.labels['probability'])

        ax.plot(xv1[1:-1],scaled1[1:])
        if unemp_distrib2 is not None:
            ax.plot(xv2[1:-1],scaled2[1:])
        plt.xlim(-max,0)
        plt.gca().set_ylim(bottom = 0)
        plt.show()

    def plot_compare_unempdistribs(self,unemp_distrib1,unemp_distrib2,max = 3,
            label2 = 'none',label1 = 'none',logy = False,diff = False,figname = None):
        #fig,ax = plt.subplots()
        max_time = 50
        nn_time = int(np.round((max_time)*self.inv_timestep))+1
        x = np.linspace(self.timestep,max_time,nn_time)
        
        print('{} keskikesto {} v {} keskikesto {} v'.format(label1,painotettu_keskiarvo(unemp_distrib1),label2,painotettu_keskiarvo(unemp_distrib2)))
        print('Skaalaamaton {} lkm {} v {} lkm {} v'.format(label1,len(unemp_distrib1),label2,len(unemp_distrib2)))
        print('Skaalaamaton {} työtpäiviä yht {} v {} työtpäiviä yht {} v'.format(label1,np.sum(unemp_distrib1),label2,np.sum(unemp_distrib2)))
        #scaled = scaled/np.sum(unemp_distrib)
        scaled1,x1 = histogrammi(unemp_distrib1,x)
        scaled1 = scaled1/np.sum(scaled1)

        scaled2,x1 = histogrammi(unemp_distrib2,x)
        scaled2 = scaled2/np.sum(scaled2)
        fig,ax = plt.subplots()
        if not diff:
            self.plot_vlines_unemp(0.5)
        ax.set_xlabel(self.labels['unemp duration'])
        ax.set_ylabel(self.labels['osuus'])
        if diff:
            ax.plot(x[:-1],scaled1-scaled2,label = label1+'-'+label2)
        else:
            ax.plot(x[:-1],scaled2,label = label2)
            ax.plot(x[:-1],scaled1,label = label1)
        if logy and not diff:
            ax.set_yscale('log')
        if not diff:
            plt.ylim(1e-4,1.0)
        #ax.legend(bbox_to_anchor = (1.05, 1), loc = 2, borderaxespad = 0.)
        ax.legend()
        plt.xlim(0,max)
        plt.gca().set_ylim(bottom = 0)
        if figname is not None:
            plt.savefig(figname+'comp_unempdistrib.'+self.figformat, format = self.figformat)

        plt.show()

    def plot_compare_virrat(self,virta1,virta2,min_time = 25,max_time = 65,label1 = 'perus',label2 = 'vaihtoehto',virta_label = 'työllisyys',ymin = None,ymax = None):
        x = np.linspace(self.min_age,self.max_age,self.n_time)

        demog2 = self.empstats.get_demog()

        scaled1 = virta1*demog2/self.episodestats.alive #/self.episodestats.alive
        scaled2 = virta2*demog2/self.episodestats.alive #/self.episodestats.alive

        fig,ax = plt.subplots()
        plt.xlim(min_time,max_time)
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel(virta_label+'virta')
        ax.plot(x,scaled1,label = label1)
        ax.plot(x,scaled2,label = label2)
        ax.legend(bbox_to_anchor = (1.05, 1), loc = 2, borderaxespad = 0.)
        if ymin is not None and ymax is not None:
            plt.ylim(ymin,ymax)

        plt.show()

    def plot_family(self,printtaa = True):
        '''
        Vanhempainvapaat ja kotihoidontuki kahden paneelin kuvioina:
        (1) vanhempainvapailla kaikki ja sukupuolittain | kht ja äitiys-/isyysvapaa sukupuolittain,
        (2) vanhempainvapailla tiloittain (5 ja 6) | vanhempien tilat (plot_states parent).
        '''
        e = self.episodestats
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        ml = e.motherleave_states
        fl = getattr(e,'fatherleave_states',[6]) # isyysvapaa työsuhteesta (6) ja ilman (19)
        def osuus(tilat_sum,gs):
            return 100*np.sum(tilat_sum[:,gs],1,keepdims = True)/np.sum(e.galive[:,gs],1,keepdims = True)
        naiset,miehet = slice(3,6),slice(0,3)
        vv_g = np.sum(e.gempstate[:,ml,:],axis = 1)+np.sum(e.gempstate[:,fl,:],axis = 1)+e.gempstate[:,7,:] # vanhempainvapaat + kht
        aiti_g = np.sum(e.gempstate[:,ml,:],axis = 1)+np.sum(e.gempstate[:,fl,:],axis = 1)

        fig,axs = plt.subplots(1,2,figsize = (14,5))
        ax = axs[0]
        ax.plot(x,100*(np.sum(e.empstate[:,ml],axis = 1)+np.sum(e.empstate[:,fl],axis = 1)+e.empstate[:,7])/e.alive[:,0],label = 'vanhempainvapailla, kaikki')
        ax.plot(x,osuus(vv_g,naiset),label = 'vanhempainvapailla, naiset')
        ax.plot(x,osuus(vv_g,miehet),label = 'vanhempainvapailla, miehet')
        ax.set_title('Vanhempainvapailla (sis. kht)')
        ax = axs[1]
        ax.plot(x,osuus(e.gempstate[:,7,:],naiset),label = 'kht, naiset')
        ax.plot(x,osuus(e.gempstate[:,7,:],miehet),label = 'kht, miehet')
        ax.plot(x,osuus(aiti_g,naiset),label = 'äitiysvapaa, naiset')
        ax.plot(x,osuus(aiti_g,miehet),label = 'isyysvapaa, miehet')
        ax.set_title('Kotihoidontuki ja äitiys-/isyysvapaa')
        for ax in axs:
            ax.set_xlabel(self.labels['age'])
            ax.set_ylabel(self.labels['ratio'])
            ax.legend(fontsize = 8)
        plt.tight_layout()
        plt.show()

        ratio_label = self.labels['ratio']
        empstate_ratio = 100*e.empstate/e.alive
        fig,axs = plt.subplots(1,2,figsize = (14,5))
        self.plot_parents_in_work(ax = axs[0])
        axs[0].set_title('Äitiys- ja isyysvapaalla')
        self.plot_states(empstate_ratio,ylabel = ratio_label,parent = True,stack = False,ax = axs[1])
        axs[1].set_title('Vanhempien tilat')
        plt.tight_layout()
        plt.show()

    def plot_kht_by_sex(self):
        '''
        Kotihoidontuki (tila 7) sukupuolittain kahden paneelin kuviona:
        osuus väestöstä iän mukaan | saajien lukumäärä iän mukaan (skaalattu väestöön).
        Tulostaa lisäksi saajamäärät sukupuolittain ja Kelan saajamäärän vertailuksi.
        '''
        e = self.episodestats
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        naiset,miehet = slice(3,6),slice(0,3)
        with np.errstate(divide = 'ignore',invalid = 'ignore'):
            osuus_n = 100*np.sum(e.gempstate[:,7,naiset],1)/np.sum(e.galive[:,naiset],1)
            osuus_m = 100*np.sum(e.gempstate[:,7,miehet],1)/np.sum(e.galive[:,miehet],1)
        lkm_n = np.squeeze(e.scale_by_sex(e.gempstate,g = 1,axis = 2)[:,7])/self.timestep # henkilöä kussakin iässä (1 v ikäluokka)
        lkm_m = np.squeeze(e.scale_by_sex(e.gempstate,g = 0,axis = 2)[:,7])/self.timestep
        summa_n = float(np.sum(lkm_n)*self.timestep)
        summa_m = float(np.sum(lkm_m)*self.timestep)
        q_stat = self.empstats.stat_participants(scale = True,lkm = True)
        avain = getattr(self.empstats,'labels',{}).get('kotihoidontuella','kotihoidontuella') # stat_participantsin avaimet ovat empstatsin output-labeleita (lang = 'eng': 'Child home care')
        havainto = q_stat.get(avain,q_stat.get('kotihoidontuella',np.nan))
        kela_m,kela_n = self.empstats.stat_kotihoidontuki_by_sex()
        print('Kotihoidontuella (malli, keskimäärin kerrallaan): naiset {:,.0f}, miehet {:,.0f}, yhteensä {:,.0f} (miesten osuus {:.1f} %)'.format(
            summa_n,summa_m,summa_n+summa_m,100*summa_m/max(1.0,summa_n+summa_m)))
        print('Kotihoidon tuen saajat vuoden aikana (Kela): naiset {:,.0f}, miehet {:,.0f}, yhteensä {:,.0f} (miesten osuus {:.1f} %)'.format(
            kela_n,kela_m,havainto,100*kela_m/(kela_m+kela_n)))

        fig,axs = plt.subplots(1,2,figsize = (14,5))
        axs[0].plot(x,osuus_n,label = 'naiset')
        axs[0].plot(x,osuus_m,label = 'miehet')
        axs[0].set_ylabel(self.labels['ratio'])
        axs[0].set_title('Kotihoidontuella, osuus väestöstä')
        axs[1].plot(x,lkm_n,label = 'naiset')
        axs[1].plot(x,lkm_m,label = 'miehet')
        axs[1].set_ylabel('henkilöä (1 v ikäluokka)')
        axs[1].set_title('Kotihoidontuella, lukumäärä')
        for ax in axs:
            ax.set_xlabel(self.labels['age'])
            ax.set_xlim(self.min_age,55)
            ax.legend(fontsize = 8)
        plt.tight_layout()
        plt.show()

    def plot_outsider(self):
        '''
        Työvoiman ulkopuolella olevat ja sairauspäivärahalla olevat kahden paneelin kuvioina:
        (1) ulkopuolella sis. kht | ilman vanhempainvapaita, (2) ulkopuolella sukupuolittain | sv-päivärahalla.
        Mukana ei opiskelijat eikä armeijassa olevat. Ulkopuolisiin sis. kht luetaan kuten havainnossa ja intensiteettien
        kalibroinnissa (get_muut) outsiderit, kotihoidontuki sekä vanhempainvapaalla ja sairauspäivärahalla ilman
        työsuhdetta olevat; työsuhteesta vapaalla olevat ovat työllisiä.
        '''
        e = self.episodestats
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        obs = 100*self.empstats.outsider_stats()
        ulko_tilat = [11,7]+[t for t in (getattr(e,nimi,None) for nimi in
                      ('motherleave_nonwork_state','sickleave_nonwork_state','fatherleave_nonwork_state')) if t is not None]
        naisia = np.sum(e.galive[:,3:6],1,keepdims = True)
        miehia = np.sum(e.galive[:,0:3],1,keepdims = True)
        sv = e.sickleave_states

        def ulk_kht(ax):
            outsiders = np.sum(e.empstate[:,ulko_tilat],axis = 1)
            ax.plot(x[1:],100*outsiders[1:]/e.alive[1:,0],label = 'työvoiman ulkopuolella, ei opiskelija, sis. kht ja vapaat ilman työsuhdetta')
            ax.plot(x[1:],obs[1:],label = 'havainto')
        def ulk(ax):
            ax.plot(x,100*e.empstate[:,11]/e.alive[:,0],label = 'työvoiman ulkopuolella, ei opiskelija, ei vanh.vapaat')
            ax.plot(x,obs,label = 'havainto')
        def ulk_sp(ax):
            ax.plot(x,100*np.sum(e.gempstate[:,ulko_tilat,3:6],axis = (1,2))[:,None]/naisia,label = 'työvoiman ulkopuolella, naiset')
            ax.plot(x,100*np.sum(e.gempstate[:,ulko_tilat,0:3],axis = (1,2))[:,None]/miehia,label = 'työvoiman ulkopuolella, miehet')
            ax.plot(x,100*self.empstats.outsider_stats(g = 1),label = self.labels['havainto, naiset'])
            ax.plot(x,100*self.empstats.outsider_stats(g = 2),label = self.labels['havainto, miehet'])
        def svraha(ax):
            ax.plot(x,100*np.sum(e.empstate[:,sv],axis = 1)/e.alive[:,0],'k-',label = 'sv-päivärahalla, kaikki')
            ax.plot(x,100*np.sum(np.sum(e.gempstate[:,sv,3:6],axis = 1),1,keepdims = True)/naisia,label = 'sv-päivärahalla, naiset')
            ax.plot(x,100*np.sum(np.sum(e.gempstate[:,sv,0:3],axis = 1),1,keepdims = True)/miehia,label = 'sv-päivärahalla, miehet')
            ex,emp_statsratio = self.empstats.stats_svpaivaraha()
            ax.plot(ex,emp_statsratio,'--',label = 'havainto: yli 230 pv svpv')
        def deco(f):
            def g(ax):
                f(ax)
                ax.set_xlabel(self.labels['age'])
                ax.set_ylabel(self.labels['ratio'])
                ax.legend(fontsize = 8)
            return g
        with np.errstate(divide = 'ignore',invalid = 'ignore'):
            self.plot_pair(deco(ulk_kht),deco(ulk),titles = ('Työvoiman ulkopuolella, sis. kotihoidontuki','Työvoiman ulkopuolella, ei vanhempainvapaita'))
            self.plot_pair(deco(ulk_sp),deco(svraha),titles = ('Työvoiman ulkopuolella sukupuolittain','Sairauspäivärahalla (tilat {})'.format(', '.join(str(k) for k in sv))))

    def plot_tulot(self,with_sal = False):
        '''
        Nettotulot henkeä kohden kahden paneelin kuvioina: kaikki | tiloittain, työttömät | työlliset.
        with_sal = True: lisäksi kaikki työlliset: nettotulo | keskipalkka, ja keskipalkka tiloittain | työlliset (plot_sal).
        '''
        e = self.episodestats
        x = self.min_age+np.arange(1,self.n_time-1)*self.timestep # rivit 1...n_time-2
        yl = 'Tulot netto tiloittain [e/v]'
        with np.errstate(divide = 'ignore',invalid = 'ignore'):
            tulot_t = e.infostats_tulot_netto_emp[1:-1,:]/self.timestep/e.empstate[1:-1,:]
        def kaikki(ax):
            tulot = e.infostats_tulot_netto[1:-1,0]/self.timestep/e.alive[1:-1,0]
            ax.plot(x,tulot,label = 'tulot netto')
            ax.set_xlabel(self.labels['age'])
            ax.set_ylabel('Tulot netto [e/v]')
            ax.legend()
        self.plot_pair(kaikki,lambda ax: self.plot_states(tulot_t,yl,stack = False,ax = ax),
                       titles = ('Nettotulot henkeä kohden','Nettotulot tiloittain'))
        # työttömien paneelin legenda paneelin sisään (eri tilat kuin oikealla)
        self.plot_pair(lambda ax: self.plot_states(tulot_t,yl,stack = False,unemp = True,ax = ax,legend_infig = True),
                       lambda ax: self.plot_states(tulot_t,yl,stack = False,emp = True,ax = ax),
                       titles = ('Nettotulot, työttömät','Nettotulot, työlliset'))
        if with_sal:
            self.plot_pair(lambda ax: self.plot_states(tulot_t,yl,stack = False,all_emp = True,ax = ax,show_legend = False),
                           lambda ax: self.plot_states(e.salaries_emp,'Keskipalkka [e/v]',stack = False,all_emp = True,ax = ax),
                           titles = ('Nettotulot, kaikki työlliset','Keskipalkka, kaikki työlliset'))
            self.plot_sal_pair()
        else:
            self.plot_states(tulot_t,yl,stack = False,all_emp = True)

    def plot_pinkslip(self,ax = None):
        '''Karenssittomien osuus työttömyystiloissa iän mukaan.'''
        pink = 100*self.episodestats.infostats_pinkslip/np.maximum(1,self.episodestats.empstate)
        self.plot_states(pink,'Karenssittomien osuus tilassa [%]',stack = False,unemp = True,add_student = False,ax = ax)

        #print([np.max((self.episodestats.infostats_pinkslip/np.maximum(1,self.episodestats.empstate))[:,k]) for k in range(self.n_groups)])

    def plot_student(self):
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        fig,ax = plt.subplots()
        ax.plot(x+self.timestep,100*np.sum(self.episodestats.empstate[:,self.episodestats.student_states],axis = 1)/self.episodestats.alive[:,0],label = 'opiskelija tai armeijassa')
        emp_statsratio = 100*self.empstats.student_stats()
        ax.plot(x,emp_statsratio,label = 'havainto')
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel(self.labels['ratio'])
        ax.legend()
        plt.show()

        x = np.linspace(self.min_age,self.max_age,self.n_time)
        if self.episodestats.working_student_state is not None:
            fig,ax = plt.subplots()
            ax.plot(x+self.timestep,100*self.episodestats.empstate[:,16]/self.episodestats.alive[:,0],label = 'opiskelija tai armeijassa + työ')
            emp_statsratio = 100*self.empstats.student_stats()
            ax.plot(x,emp_statsratio,label = 'havainto')
            ax.set_xlabel(self.labels['age'])
            ax.set_ylabel(self.labels['ratio'])
            ax.legend()
            plt.show()

        fig,ax = plt.subplots()
        emp_statsratio = 100*self.empstats.student_stats()
        diff = 100.0*np.sum(self.episodestats.empstate[:,self.episodestats.student_states],axis = 1)/self.episodestats.alive[:,0]-emp_statsratio
        ax.plot(x+self.timestep,diff,label = 'opiskelija tai armeijassa, virhe')
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel(self.labels['ratio'])
        ax.legend()
        plt.show()

    def plot_kassanjasen(self,fig=None,ax=None):
        '''Työttömyyskassan jäsenten osuus elossa olevista ja havainto. Jos fig ja ax annetaan, ei show.'''
        x2,vrt = self.empstats.get_kassanjasenyys_rate()
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        nofig = False
        if fig is None:
            nofig = True
            fig,ax = plt.subplots()
        jasenia = 100.0*self.episodestats.infostats_kassanjasen/self.episodestats.alive
        ax.plot(x,jasenia,label = 'työttömyyskassan jäsenien osuus kaikista')
        ax.plot(x2,100.0*vrt,label = 'havainto')
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel(self.labels['ratio'])
        ax.legend()
        if nofig:
            plt.show()
        mini = np.nanmin(jasenia)
        maxi = np.nanmax(jasenia)
        print('Kassanjäseniä min {:1f} % max {:1f} %'.format(mini,maxi))

    def plot_group_student(self):
        '''Opiskelijat ja armeijassa olevat sukupuolittain | ero havaintoon, kahden paneelin kuviona.'''
        e = self.episodestats
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        osuudet = {}
        for nimi,gs in (('Miehet',slice(0,3)),('Naiset',slice(3,6))):
            opiskelijat = np.sum(np.sum(e.gempstate[:,e.student_states,gs],axis = 1),axis = 1)
            osuudet[nimi] = 100*opiskelijat/np.sum(e.galive[:,gs],1)
        obs_w = 100*self.empstats.student_stats(g = 1)
        obs_m = 100*self.empstats.student_stats(g = 2)
        def osuus(ax):
            for nimi,y in osuudet.items():
                ax.plot(x,y,label = 'Opiskelijat+Armeija '+nimi)
            ax.plot(x,obs_w,label = self.labels['havainto, naiset'])
            ax.plot(x,obs_m,label = self.labels['havainto, miehet'])
        def ero(ax):
            ax.plot(x,obs_w-np.reshape(osuudet['Naiset'],obs_w.shape),label = 'ero, naiset')
            ax.plot(x,obs_m-np.reshape(osuudet['Miehet'],obs_m.shape),label = 'ero, miehet')
            ax.axhline(0,color = 'gray',lw = 0.5)
        def deco(f):
            def g(ax):
                f(ax)
                ax.set_xlabel(self.labels['age'])
                ax.set_ylabel(self.labels['ratio'])
                ax.legend(fontsize = 8)
            return g
        with np.errstate(divide = 'ignore',invalid = 'ignore'):
            self.plot_pair(deco(osuus),deco(ero),titles = ('Opiskelijat ja armeija','Ero havaintoon (havainto - malli)'))

    def plot_group_disab(self,xstart = None,xend = None,ax = None,show_legend = True):
        '''Työkyvyttömyyseläkkeellä olevien osuus sukupuolittain ja havainnot. Jos ax annetaan, ei show.'''
        noshow = ax is not None
        if ax is None:
            fig,ax = plt.subplots()
        for gender in range(2):
            if gender== 0:
                leg = 'TK Miehet'
                opiskelijat = np.sum(self.episodestats.gempstate[:,3,0:3],axis = 1)
                alive = np.zeros((self.episodestats.galive.shape[0],1))
                alive[:,0] = np.sum(self.episodestats.galive[:,0:3],1)
            else:
                leg = 'TK Naiset'
                opiskelijat = np.sum(self.episodestats.gempstate[:,3,3:6],axis = 1)
                alive = np.zeros((self.episodestats.galive.shape[0],1))
                alive[:,0] = np.sum(self.episodestats.galive[:,3:6],1)

            opiskelijat = np.reshape(opiskelijat,(self.episodestats.galive.shape[0],1))
            osuus = 100*opiskelijat/alive
            x = np.linspace(self.min_age,self.max_age,self.n_time)
            ax.plot(x,osuus,label = leg)

        ax.plot(x,100*self.empstats.disab_stat_ETK(g = 1),label = self.labels['havainto, naiset'])
        ax.plot(x,100*self.empstats.disab_stat_ETK(g = 2),label = self.labels['havainto, miehet'])
        ax.plot(x,100*self.empstats.disab_stat_TK(g = 1),label = 'havainto, naiset, TK')
        ax.plot(x,100*self.empstats.disab_stat_TK(g = 2),label = 'havainto, miehet,TK')
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel(self.labels['ratio'])
        if show_legend:
            ax.legend(bbox_to_anchor = (1.05, 1), loc = 2, borderaxespad = 0.)
        if xstart is not None:
            ax.set_xlim([xstart,xend])
            # y-akseli näkyvän ikävälin mukaan
            ymax = max(np.nanmax(np.where((l.get_xdata() >= xstart) & (l.get_xdata() <= xend),l.get_ydata(),np.nan)) for l in ax.get_lines())
            if np.isfinite(ymax) and ymax > 0:
                ax.set_ylim(0,1.05*ymax)
        if not noshow:
            plt.show()

    def comp_cum_mortality(self,groups) -> np.ndarray:
        '''
        Kumulatiivinen kuolleisuus (%) 18-vuotiaasta iän mukaan ryhmille groups (miehet 0-2, naiset 3-5).
        Lasketaan askelittaisista kuolemanvaaroista: askeleella t kuolleet / edellisellä askeleella mallissa elossa
        olleet (Suomessa tai ulkomailla). Ulkomailla asuvat ovat elossa, ja myöhemmin saapuvat maahanmuuttajat ovat
        riskijoukossa vasta saapumisestaan, joten tulos on vertailukelpoinen kuolleisuustaulun kanssa.
        '''
        e = self.episodestats
        in_model = np.sum(e.gempstate[:,:,groups],axis = (1,2)).astype(float)
        dead = np.sum(e.gempstate[:,15,groups],axis = 1).astype(float)
        deaths = np.maximum(0.0,np.diff(dead))
        at_risk = in_model[:-1]-dead[:-1]
        h = np.where(at_risk > 0,deaths/np.maximum(at_risk,1.0),0.0)
        return 100*np.concatenate(([0.0],1.0-np.cumprod(1.0-h)))

    def comp_cum_mortality_table(self,sex: int) -> np.ndarray:
        '''
        Kumulatiivinen kuolleisuus (%) 18-vuotiaasta ympäristön kuolleisuustaulusta (Tilastokeskus, sukupuolittain;
        koulutusryhmien kertoimet painotettuna ryhmäpainoilla, joilla ne on normeerattu). sex 0 = miehet, 1 = naiset.
        '''
        envu = self.env.unwrapped
        mi = envu.mort_intensity # askelittaiset todennäköisyydet iän (v) mukaan
        w = np.asarray(envu.rates.group_weights[sex],dtype = float)
        q_sex = mi[:,3*sex:3*sex+3]@(w/w.sum())
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        q = q_sex[np.minimum(np.floor(x[:-1]+1e-6).astype(int),len(q_sex)-1)]
        return 100*np.concatenate(([0.0],1.0-np.cumprod(1.0-q)))

    def plot_group_mort(self,xstart = None,xend = None):
        '''
        Kumulatiivinen kuolleisuus 18-vuotiaasta sukupuolittain: malli (comp_cum_mortality) ja ympäristön
        kuolleisuustaulu (comp_cum_mortality_table). Ulkomailla asuvia ja vielä saapumattomia maahanmuuttajia
        ei lasketa kuolleiksi.
        '''
        fig,ax = plt.subplots()
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        for sex,name,color in ((0,'miehet','C0'),(1,'naiset','C1')):
            groups = [3*sex,3*sex+1,3*sex+2]
            ax.plot(x,self.comp_cum_mortality(groups),color = color,label = f'malli, {name}')
            ax.plot(x,self.comp_cum_mortality_table(sex),color = color,ls = '--',label = f'kuolleisuustaulu, {name}')
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel('Kuolleet 18 v jälkeen (%)')
        ax.legend(bbox_to_anchor = (1.05, 1), loc = 2, borderaxespad = 0.)
        ax.set_xlim([self.min_age if xstart is None else xstart,self.max_age if xend is None else xend])
        plt.show()

    def plot_taxes(self,figname = None):
        '''
        Verojen jakautuminen kahden paneelin kuvioina: osuudet ryhmittäin (pylväät) | kaikki verot tiloittain,
        valtionvero | kunnallisvero tiloittain.
        '''
        valtionvero_ratio = 100*self.episodestats.infostats_valtionvero_distrib/np.reshape(np.sum(self.episodestats.infostats_valtionvero_distrib,1),(-1,1))
        kunnallisvero_ratio = 100*self.episodestats.infostats_kunnallisvero_distrib/np.reshape(np.sum(self.episodestats.infostats_kunnallisvero_distrib,1),(-1,1))
        vero_ratio = 100*(self.episodestats.infostats_kunnallisvero_distrib+self.episodestats.infostats_valtionvero_distrib)/(np.reshape(np.sum(self.episodestats.infostats_valtionvero_distrib,1),(-1,1))+np.reshape(np.sum(self.episodestats.infostats_kunnallisvero_distrib,1),(-1,1)))

        valtionvero_osuus,kunnallisvero_osuus,vero_osuus = self.episodestats.comp_taxratios()

        print('Valtionveron maksajien osuus\n{}'.format(self.v2_groupstates(valtionvero_osuus)))
        print('Kunnallisveron maksajien osuus\n{}'.format(self.v2_groupstates(kunnallisvero_osuus)))
        print('Veronmaksajien osuus\n{}'.format(self.v2_groupstates(vero_osuus)))

        def ryhmat(ax):
            ryhma = ['Etuudella','Työssä','Eläkkeellä']
            df = pd.DataFrame({'kaikki verot': self.group_taxes(vero_osuus)[:3],
                               'valtionvero': self.group_taxes(valtionvero_osuus)[:3],
                               'kunnallisvero': self.group_taxes(kunnallisvero_osuus)[:3]},index = ryhma)
            df.plot.bar(ax = ax,rot = 0)
            ax.set_ylabel('Osuus veroista [%]')
            ax.set_ylim(0,100)
            ax.legend(fontsize = 8)

        yl = 'Osuus {} tilassa [%]'
        self.plot_pair(ryhmat,lambda ax: self.plot_states(vero_ratio,ylabel = yl.format('veroista'),stack = True,ax = ax),
                       titles = ('Verojen jakautuminen ryhmittäin','Kaikki verot tiloittain'),
                       figname = None if figname is None else figname+'_stack')
        self.plot_pair(lambda ax: self.plot_states(valtionvero_ratio,ylabel = yl.format('valtionverosta'),stack = True,ax = ax,show_legend = False),
                       lambda ax: self.plot_states(kunnallisvero_ratio,ylabel = yl.format('kunnallisverosta'),stack = True,ax = ax),
                       titles = ('Valtionvero tiloittain','Kunnallisvero tiloittain'),sharey = True,
                       figname = None if figname is None else figname+'_stack_vv_kv')

    def group_taxes(self,ratios):
        return self.episodestats.group_taxes(ratios) # yksi määrittely episodestatsissa


    def v2_states(self,x):
        return 'Ansiosidonnaisella {:.2f}\nKokoaikatyössä {:.2f}\nVanhuuseläkeläiset {:.2f}\nTyökyvyttömyyseläkeläiset {:.2f}\n'.format(x[0],x[1],x[2],x[3])+\
          'Putkessa {:.2f}\nÄitiysvapaalla {:.2f}\nIsyysvapaalla {:.2f}\nKotihoidontuella {:.2f}\n'.format(x[4],x[5],x[6],x[7])+\
          'VE+OA {:.2f}\nVE+kokoaika {:.2f}\nOsa-aikatyö {:.2f}\nTyövoiman ulkopuolella {:.2f}\n'.format(x[8],x[9],x[10],x[11])+\
          'Opiskelija/Armeija {:.2f}\nTM-tuki {:.2f}\n'.format(sum(x[k] for k in self.episodestats.student_states),x[13])+\
          ('Äitiysvapaalla ilman työsuhdetta {:.2f}\n'.format(x[16]) if self.episodestats.motherleave_nonwork_state is not None else '')+\
          ('Sairauspäivärahalla, työsuhde {:.2f}\nSairauspäivärahalla ilman työsuhdetta {:.2f}\n'.format(x[14],x[17]) if self.episodestats.sickleave_nonwork_state is not None else '')+\
          ('Isyysvapaalla ilman työsuhdetta {:.2f}\n'.format(x[19]) if getattr(self.episodestats,'fatherleave_nonwork_state',None) is not None else '')

    def v2_groupstates(self,xx):
        x = self.group_taxes(xx)
        return 'Etuudella olevat {:.2f}\nTyössä {:.2f}\nEläkkeellä {:.2f}\n'.format(x[0],x[1],x[2])

    def plot_children(self,figname = None):
        '''
        Lapset kahden paneelin kuvioina: (1) lasten lukumäärä iän mukaan | syntyneet äidin iän mukaan,
        save_pop-datalla lisäksi (2) lapsiperheet lasten lukumäärän mukaan | kotitaloudet 40 v iässä ja
        (3) työllisyysaste | htv-aste nuorimman lapsen iän mukaan.
        '''
        c3,c7,c18,c_vrt = self.episodestats.comp_children()

        print('Alle 3v lapsia {:.0f}, alle 7v lapsia {:.0f}, alle 18v lapsia {:.0f} vrt {:.0f}'.format(np.sum(c3),np.sum(c7),np.sum(c18),np.sum(c_vrt)))

        fig,axs = plt.subplots(1,2,figsize = (14,5))
        self.plot_y(c3,label = 'Alle 3v lapset',
                    y2 = c7,label2 = 'Alle 7v lapset',
                    y3 = c18,label3 = 'Alle 18v lapset',
                    ylabel = 'Lapsia (lkm)',title = 'Lapset iän mukaan',
                    show_legend = True, max_age=75,ax = axs[0])

        x,c3,c7,c18,c_vrt = self.episodestats.comp_children_ages()
        vrt_c18 = self.empstats.children_ages()
        ax = axs[1]
        ax.set_title('Syntyneet äidin iän mukaan')
        if self.episodestats.save_pop:
            xb,births = self.episodestats.comp_births_by_age()
            print('Syntyneitä vuodessa: malli {:.0f}, mallin naiset x hedelmällisyys {:.0f}, havainto {:.0f}'.format(np.sum(births),np.sum(c_vrt),np.sum(vrt_c18[:,1])))
            ax.plot(xb,births,label = 'malli')
        ax.plot(x,c_vrt,label = 'mallin naiset x hedelmällisyys')
        ax.plot(vrt_c18[:,0],vrt_c18[:,1],label = 'havainto')
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel('syntyneitä vuodessa')
        ax.legend(fontsize = 8)
        plt.tight_layout()
        plt.show()

        if self.episodestats.save_pop:
            fig,axs = plt.subplots(1,2,figsize = (14,5))
            for ax,(h,edges),otsikko in zip(axs,
                    (self.episodestats.comp_children_hist(),self.episodestats.comp_children_age_hist()),
                    ('Lapsiperheet alle 18v lasten lukumäärän mukaan','Kotitaloudet lasten lukumäärän mukaan 40 vuoden iässä')):
                centers = (edges[:-1]+edges[1:])/2
                ax.bar(centers, h)
                ax.set_title(otsikko)
                ax.set_xlabel('lapsia (viimeinen luokka 11+)')
                ax.set_ylabel('kotitalouksia')
            plt.tight_layout()
            plt.show()

            cemp_n,cemp_htv = self.episodestats.comp_emp_by_children()
            groups = ['alle 3v','3-6v','7-17v','ei lapsia'] # nuorimman lapsen ikä
            columns = ['yhteensä','naiset','miehet'] # comp_emp_by_children: sarakkeet 0 = kaikki, 1 = naiset, 2 = miehet

            fig,axs = plt.subplots(1,2,figsize = (14,5),sharey = True)
            pd.DataFrame(100*cemp_n,columns = columns,index = groups).plot.bar(ax = axs[0],ylim = (0,100),
                title = 'työllisyysaste (%) nuorimman lapsen iän mukaan, 18-49v')
            pd.DataFrame(100*cemp_htv,columns = columns,index = groups).plot.bar(ax = axs[1],ylim = (0,100),
                title = 'htv-aste (%) nuorimman lapsen iän mukaan, 18-49v')
            axs[1].tick_params(labelleft = True)
            plt.tight_layout()
            plt.show()

    def plot_emp_vs_workforce(self,empstate=None,alive=None,figname = None,ax = None,legend_infig = False):
        '''
        Plot employment as a proportion of workforce
        '''
        if empstate is None:
            empstate = self.episodestats.empstate
        if alive is None:
            alive = self.episodestats.alive
        
        workforce = self.episodestats.comp_workforce(empstate,alive)
        tyollisyysaste,osatyoaste,tyottomyysaste,ka_tyottomyysaste = \
            self.episodestats.comp_empratios(empstate,alive,unempratio = False)

        tyolliset_osuus,tyottomat_osuus,vella_osuus = self.episodestats.comp_decisionratios(empstate,alive)

        pred_empratio = 1.0-tyottomyysaste

        age_label = self.labels['age']
        ratio_label = self.labels['osuus']

        x = np.linspace(self.min_age,self.max_age,self.n_time)
        if ax is None:
            fig,ax = plt.subplots()
            noshow = False
        else:
            noshow = True
        ax.stackplot(x,100*tyolliset_osuus,100*tyottomat_osuus,100*vella_osuus,
            labels = (self.labels['työssä'],self.labels['työttömänä'],self.labels['eläkkeellä'])) #, colors = pal) pal = sns.color_palette("hls", self.n_employment)  # hls, husl, cubehelix
        unemp_statsratio = self.empstats.unempratio_stats(g = 0)
        wf_stats = self.empstats.workforce_stats(g = 0)
        empl_stats = self.empstats.emp_stats_tyossakayntitutkimus(g = 0)
        unemps_stats = self.empstats.unemp_stats_tyossakayntitutkimus(g = 0)
        pen_stats = self.empstats.pensioner_stats(g = 0)
        wf_statsratio = (unemps_stats + empl_stats)/(unemps_stats + empl_stats + pen_stats)*100
        emp_statsratio = (empl_stats)/(unemps_stats + empl_stats + pen_stats)*100
        #emp_statsratio = 100*(1.0-unemp_statsratio*wf_stats-pen_stats)
        ax.plot(x,wf_statsratio,ls = '--',label = 'Work force obs')
        ax.plot(x,emp_statsratio,ls = '-.',color = 'w',label = 'Employment obs')
        ax.set_xlabel(age_label)
        ax.set_ylabel('Proportion [%]')
        if legend_infig:
            leg = ax.legend(bbox_to_anchor = (0.05, 0.4), loc = 2, borderaxespad = 0.)
            #leg.get_frame().set_edgecolor('b')
            #leg.get_frame().set_linewidth(0.0)
            #leg.get_frame().set_facecolor('none')
        else:
            ax.legend(bbox_to_anchor = (1.05, 1), loc = 2, borderaxespad = 0.)
        ax.set_ylim([0,100])
        ax.set_xlim([18,75])
        if not noshow:
            if figname is not None:
                plt.savefig(figname+'workforce_vs_emp.'+self.figformat, format = self.figformat)
            plt.show()                    

    def plot_workforce(self,empstate=None,alive=None,figname = None,ax = None):
        '''
        Plot workforce ratio
        '''
        workforce = 100*self.episodestats.comp_workforce(self.episodestats.empstate,self.episodestats.alive,ratio = True)

        age_label = self.labels['age']
        ratio_label = self.labels['osuus']

        x = np.linspace(self.min_age,self.max_age,self.n_time)
        if ax is None:
            fig,ax = plt.subplots()
            noshow = False
        else:
            noshow = True
        ax.plot(x,workforce,label = self.labels['malli'])
        emp_statsratio = 100*self.empstats.workforce_stats()
        ax.plot(x,emp_statsratio,ls = '--',label = self.labels['havainto'])
        ax.set_xlabel(age_label)
        ax.set_ylabel(self.labels['työvoima %'])
        ax.legend()
        if not noshow:
            if figname is not None:
                plt.savefig(figname+'workforce.'+self.figformat, format = self.figformat)
            plt.show()

    def plot_emp(self,figname = None,tyovoimatutkimus = False,palette_EK = False):

        if palette_EK:
            csfont,pal = setup_EK_fonts()
        else:
            csfont = {}

        tyollisyysaste,osatyoaste,tyottomyysaste,ka_tyottomyysaste = \
            self.episodestats.comp_empratios(self.episodestats.empstate,self.episodestats.alive,unempratio = False)

        age_label = self.labels['age']
        ratio_label = self.labels['osuus']

        x = np.linspace(self.min_age,self.max_age,self.n_time)

        emp_statsratio_tkt = 100*self.empstats.emp_stats(tyossakayntitutkimus = True)

        fig,axs = plt.subplots(1,2,figsize = (14,5))
        ax = axs[0]
        ax.plot(x,tyollisyysaste,label = self.labels['malli'])
        if tyovoimatutkimus:
            emp_statsratio_tvt = 100*self.empstats.emp_stats(tyossakayntitutkimus = False)
            ax.plot(x,emp_statsratio_tvt,ls = '--',label = self.labels['havainto']+' työvoimatilasto')
        ax.plot(x,emp_statsratio_tkt,ls = '--',label = self.labels['havainto']+' työssäkäyntitilasto')
        ax.set_xlabel(age_label,**csfont)
        ax.set_ylabel(self.labels['tyollisyysaste %'],**csfont)
        ax.set_title('Työllisyysaste')
        ax.legend()

        ax = axs[1]
        ax.stackplot(x,osatyoaste,100-osatyoaste,
                    labels = ('osatyössä','kokoaikaisessa työssä'))
        ax.legend(fontsize = 8)
        ax.set_ylim([0,100])
        ax.set_xlabel(age_label,**csfont)
        ax.set_ylabel(ratio_label,**csfont)
        ax.set_title('Osa- ja kokoaikatyö työllisistä')
        plt.tight_layout()
        if figname is not None:
            plt.savefig(figname+'tyollisyysaste.'+self.figformat, format = self.figformat)
        plt.show()

    def plot_emp_ax(self,ax,title = None,age_label = '',plot_legend = False,palette_EK = True):
        '''
        Piirtää mallin ja työssäkäyntitilaston työllisyysasteen iän mukaan annettuun akseliin ax
        (yksi paneeli plot_emp_years-kuvaan).
        '''
        csfont = setup_EK_fonts()[0] if palette_EK else {}

        tyollisyysaste,osatyoaste,tyottomyysaste,ka_tyottomyysaste = \
            self.episodestats.comp_empratios(self.episodestats.empstate,self.episodestats.alive,unempratio = False)

        x = np.linspace(self.min_age,self.max_age,self.n_time)
        emp_statsratio_tkt = 100*self.empstats.emp_stats(tyossakayntitutkimus = True)

        if title is not None:
            ax.set_title(title)
        ax.plot(x,tyollisyysaste,label = 'Life cycle model',color = 'black')
        ax.plot(x,emp_statsratio_tkt,ls = '--',label = 'Observation',color = 'gray')
        ax.set_xlabel(age_label,**csfont)
        ax.set_ylabel('Employment rate %',**csfont)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        if plot_legend:
            ax.legend(frameon = False)

    def plot_emp_by_background(self,figname = None,palette_EK = False,min_age = 20,max_age = 64):
        '''
        Ulkomaalais- ja suomalaistaustaisten sekä kaikkien työllisyysaste iän mukaan (kuvio) ja 20-64-vuotiaiden
        työllisyysaste sukupuolittain verrattuna työvoimatutkimukseen (taulukko). Vain, jos mallissa on taustatieto.
        '''
        e = self.episodestats
        if not hasattr(e,'comp_emprate_by_background'):
            return
        q = e.comp_emprate_by_background(min_age,max_age)
        if not q:
            return
        csfont = setup_EK_fonts()[0] if palette_EK else {}

        fig,ax = plt.subplots(figsize = (8,5))
        x = q['ages']
        for (tausta,nimi,ls) in (('kaikki','kaikki','-'),('suom','suomalaistaustaiset','-'),('ulk','ulkomaalaistaustaiset','-')):
            ax.plot(x,q['profile'][(tausta,'kaikki')],ls = ls,label = 'malli, '+nimi)
        emp_tkt = 100*self.empstats.emp_stats(tyossakayntitutkimus = True)
        ax.plot(np.linspace(self.min_age,self.max_age,self.n_time),emp_tkt,ls = '--',color = 'gray',
                label = self.labels['havainto']+', kaikki (työssäkäyntitilasto)')
        ax.set_xlim([self.min_age,min(self.max_age,70)])
        ax.set_ylim([0,100])
        ax.set_xlabel(self.labels['age'],**csfont)
        ax.set_ylabel(self.labels['tyollisyysaste %'],**csfont)
        ax.set_title('Työllisyysaste taustan mukaan')
        ax.legend()
        plt.tight_layout()
        if figname is not None:
            plt.savefig(figname+'tyollisyysaste_tausta.'+self.figformat, format = self.figformat)
        plt.show()

        stat = self.empstats.stat_emprate_by_background()
        rows = {}
        for sukupuoli,nimi in (('miehet','Miehet'),('naiset','Naiset'),('kaikki','Yhteensä')):
            r = {}
            for tausta,tnimi in (('suom','suomalaistaustaiset'),('ulk','ulkomaalaistaustaiset'),('kaikki','kaikki')):
                r[tnimi+' malli'] = q['rate'][(tausta,sukupuoli)]
                r[tnimi+' TVT'] = stat[(tausta,sukupuoli)]
            r['ero ulk-suom malli'] = r['ulkomaalaistaustaiset malli']-r['suomalaistaustaiset malli']
            r['ero ulk-suom TVT'] = r['ulkomaalaistaustaiset TVT']-r['suomalaistaustaiset TVT']
            rows[nimi] = r
        df = pd.DataFrame.from_dict(rows,orient = 'index')
        print(f'Työllisyysaste {min_age}-{max_age}-vuotiaista (%) taustan ja sukupuolen mukaan; '
              f'TVT = työvoimatutkimus (Tilastokeskus 15bm, {min(max(self.year,2023),2025)})')
        print(tabulate(df.T, headers = 'keys', tablefmt = 'psql', floatfmt = ".1f"))

    def comp_tyoaika_tausta(self,min_age = 20,max_age = 64) -> dict:
        '''
        Työssä olevien (tilat 1, 8, 9 ja 10) työaikajakauma taustan ja sukupuolen mukaan iässä min_age..max_age, painotettuna
        ikä- ja ryhmäpainoin. Palauttaa dictin (tausta,sukupuoli) -> (jakauma [%] työajoille 8,16,...,48 h, keskityöaika [h]),
        tausta 'ulk' | 'suom'. Tyhjä, jos taustaa tai yksilötason työaikoja ei ole tallennettu.
        '''
        e = self.episodestats
        imm,pt_act = getattr(e,'popimmigrant',None),getattr(e,'infostats_pop_pt_act',None)
        if not getattr(e,'save_pop',False) or imm is None or pt_act is None or not np.any(imm > 0):
            return {}
        ika = self.min_age+np.arange(e.popempstate.shape[0])*self.timestep
        rivit = np.flatnonzero((ika >= min_age) & (ika < max_age+1))
        emp = e.popempstate[rivit]
        n = emp.shape[1]
        # työaikaluokka 0-5 kuten comp_tyoaika_lapset: osa-aikatyössä (8,10) 8-24 h, kokoaikatyössä (1,9) 32-48 h; muut negatiivisia
        luokka = np.where(np.isin(emp,[8,10]),0,np.where(np.isin(emp,[1,9]),3,-10))+pt_act[rivit,:n].astype(int)
        paino = np.asarray(e.get_scalex())[rivit,:1]*e.get_pop_weights()[rivit,:n]
        tunnit = np.arange(8,49,8)
        ulk,naiset = imm[:n] > 0,e.infostats_group[:n,0] >= 3
        tulos = {}
        for tausta,tm in (('ulk',ulk),('suom',~ulk)):
            for sukupuoli,sm in (('miehet',~naiset),('naiset',naiset)):
                lk,w = luokka[:,tm & sm],paino[:,tm & sm]
                lkm = np.bincount(lk[lk >= 0],weights = w[lk >= 0],minlength = 6)
                summa = np.sum(lkm)
                tulos[tausta,sukupuoli] = (100*lkm/summa,np.sum(tunnit*lkm)/summa) if summa > 0 else (np.full(6,np.nan),np.nan)
        return tulos

    def plot_emp_foreign(self,figname = None,min_age = 20,max_age = 64):
        '''
        Ulkomaalaistaustaisten työskentely sukupuolittain, vertailuna suomalaistaustaiset:
        (1) työllisyysaste iän mukaan | työllisyysaste iässä min_age..max_age verrattuna työvoimatutkimukseen
        (2) työssä olevien viikkotyöaika, miehet | naiset.
        Selitys tulostetaan ennen kuvia. Vain, jos mallissa on taustatieto.
        '''
        e = self.episodestats
        q = e.comp_emprate_by_background(min_age,max_age) if hasattr(e,'comp_emprate_by_background') else {}
        if not q:
            return
        stat = self.empstats.stat_emprate_by_background()
        tyoaika = self.comp_tyoaika_tausta(min_age,max_age)
        taustat = (('ulk','ulkomaalaistaustaiset','-'),('suom','suomalaistaustaiset','--'))
        varit = {'miehet': 'tab:blue','naiset': 'tab:orange'}
        tvt = min(max(self.year,2023),2025)

        print_html('<h3>Ulkomaalaistaustaisten työskentely</h3>'
                   f'<p>Ensimmäinen kuvapari kertoo, kuinka suuri osa on työllisiä.</p><ul>'
                   '<li><b>Vasemmalla</b> on työllisyysaste iän mukaan. Yhtenäinen viiva on ulkomaalaistaustaiset, katkoviiva suomalaistaustaiset.</li>'
                   f'<li><b>Oikealla</b> on {min_age}-{max_age}-vuotiaiden työllisyysaste mallissa ja työvoimatutkimuksessa '
                   f'(Tilastokeskus 15bm, {tvt}).</li></ul>'
                   +(f'<p>Toinen kuvapari näyttää työssä olevien {min_age}-{max_age}-vuotiaiden viikkotyöajan. Pylväät summautuvat '
                     'kussakin ryhmässä sataan prosenttiin.</p>' if tyoaika else '')
                   +'<p>Työllisiin luetaan myös työsuhteesta vanhempainvapaalla ja sairauspäivärahalla olevat. Ulkomaalaistaustaisia on '
                   'simuloinnissa vähän, joten yksittäisen ikävuoden luku vaihtelee satunnaisesti.</p>')

        def ika(ax):
            for tausta,nimi,ls in taustat:
                for sukupuoli,vari in varit.items():
                    ax.plot(q['ages'],q['profile'][(tausta,sukupuoli)],ls = ls,color = vari,alpha = 1.0 if tausta=='ulk' else 0.6,
                            label = f'{nimi}, {sukupuoli}')
            ax.set_xlim([self.min_age,min(self.max_age,70)])
            ax.set_ylim([0,100])
            ax.set_xlabel(self.labels['age'])
            ax.set_ylabel(self.labels['tyollisyysaste %'])
            ax.legend(fontsize = 8)
        def taso(ax):
            ryhmat = [(tausta,sukupuoli) for tausta,_,_ in taustat for sukupuoli in ('miehet','naiset','kaikki')]
            x = np.arange(len(ryhmat))+np.repeat([0,0.5],3)
            for siirto,arvot,nimi,vari in ((-0.2,q['rate'],'malli','tab:blue'),(0.2,stat,f'työvoimatutkimus {tvt}','tab:gray')):
                pylvaat = ax.bar(x+siirto,[arvot[r] for r in ryhmat],width = 0.4,label = nimi,color = vari)
                ax.bar_label(pylvaat,fmt = '%.0f',fontsize = 8)
            ax.set_xticks(x)
            ax.set_xticklabels([('ulkomaalaist.' if tausta=='ulk' else 'suomalaist.')+'\n'+sukupuoli for tausta,sukupuoli in ryhmat],fontsize = 8)
            ax.set_ylim([0,100])
            ax.set_ylabel(self.labels['tyollisyysaste %'])
            ax.legend(fontsize = 8)
        self.plot_pair(ika,taso,titles = ('Työllisyysaste iän mukaan',f'Työllisyysaste, {min_age}-{max_age}-vuotiaat'),
                       figname = None if figname is None else figname+'tyollisyysaste_ulkomaalaistaustaiset')

        if tyoaika:
            tunnit = np.arange(8,49,8)
            def jakauma(sukupuoli):
                def f(ax):
                    for i,(tausta,nimi,_) in enumerate(taustat):
                        osuus,ka = tyoaika[tausta,sukupuoli]
                        ax.bar(tunnit+3*(i-0.5),osuus,width = 3,label = f'{nimi}, ka {ka:.1f} h',
                               color = varit[sukupuoli],alpha = 1.0 if tausta=='ulk' else 0.45)
                    ax.set_xticks(tunnit)
                    ax.set_xlabel(self.labels['Työaika [h]'])
                    ax.set_ylabel('Osuus työssä olevista [%]')
                    ax.legend(fontsize = 8)
                return f
            self.plot_pair(jakauma('miehet'),jakauma('naiset'),titles = ('Viikkotyöaika, miehet','Viikkotyöaika, naiset'),sharey = True,
                           figname = None if figname is None else figname+'tyoaika_ulkomaalaistaustaiset')

    def plot_savings(self):
        savings_0 = np.zeros((self.n_time,1))
        savings_1 = np.zeros((self.n_time,1))
        savings_2 = np.zeros((self.n_time,1))
        act_savings_0 = np.zeros((self.n_time,1))
        act_savings_1 = np.zeros((self.n_time,1))
        act_savings_2 = np.zeros((self.n_time,1))

        for t in range(self.n_time):
            state_0 = np.argwhere(self.episodestats.popempstate[t,:]== 0)
            savings_0[t] = np.mean(self.episodestats.infostats_savings[t,state_0[:]])
            act_savings_0[t] = np.mean(self.sav_actions[t,state_0[:]])
            state_1 = np.argwhere(self.episodestats.popempstate[t,:]== 1)
            savings_1[t] = np.mean(self.episodestats.infostats_savings[t,state_1[:]])
            act_savings_1[t] = np.mean(self.sav_actions[t,state_1[:]])
            state_2 = np.argwhere(self.episodestats.popempstate[t,:]== 2)
            savings_2[t] = np.mean(self.episodestats.infostats_savings[t,state_2[:]])
            act_savings_2[t] = np.mean(self.sav_actions[t,state_2[:]])

        fig,ax = plt.subplots()
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        savings = np.mean(self.episodestats.infostats_savings,axis = 1)
        ax.plot(x,savings,label = 'savings all')
        ax.legend()
        plt.title('Savings all')
        plt.show()

        fig,ax = plt.subplots()
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        savings = np.mean(self.episodestats.infostats_savings,axis = 1)
        ax.plot(x,savings_0,label = 'unemp')
        ax.plot(x,savings_1,label = 'emp')
        ax.plot(x,savings_2,label = 'retired')
        plt.title('Savings by emp state')
        ax.legend()
        plt.show()

        fig,ax = plt.subplots()
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        savings = np.mean(self.sav_actions,axis = 1)
        savings_plus = np.nanmean(np.where(self.sav_actions>0,self.sav_actions,np.nan),axis = 1)[:,None]
        savings_minus = np.nanmean(np.where(self.sav_actions<0,self.sav_actions,np.nan),axis = 1)[:,None]
        ax.plot(x[1:],savings[1:],label = 'savings action')
        ax.plot(x[1:],savings_plus[1:],label = '+savings')
        ax.plot(x[1:],savings_minus[1:],label = '-savings')
        ax.legend()
        plt.title('Saving action')
        plt.show()

        fig,ax = plt.subplots()
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        pops = np.random.randint(self.episodestats.n_pop,size = 20)
        ax.plot(x,self.episodestats.infostats_savings[:,pops],label = 'savings all')
        #ax.legend()
        plt.title('Savings all')
        plt.show()

        fig,ax = plt.subplots()
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        savings = self.sav_actions[:,pops]
        ax.plot(x[1:],savings[1:,:],label = 'savings action')
        #ax.legend()
        plt.title('Saving action')
        plt.show()

        fig,ax = plt.subplots()
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        savings = np.mean(self.episodestats.infostats_savings,axis = 1)
        ax.plot(x[1:],act_savings_0[1:],label = 'unemp')
        ax.plot(x[1:],act_savings_1[1:],label = 'emp')
        ax.plot(x[1:],act_savings_2[1:],label = 'retired')
        plt.title('Saving action by emp state')
        ax.legend()
        plt.show()

    def plot_emp_by_gender(self,figname = None):
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        for gender in range(2):
            if gender<1:
                empstate_ratio = 100*np.sum(self.episodestats.gempstate[:,:,0:3],axis = 2)/(np.sum(self.episodestats.galive[:,0:3],axis = 1)[:,None])
                genderlabel = 'miehet'
            else:
                empstate_ratio = 100*np.sum(self.episodestats.gempstate[:,:,3:6],axis = 2)/(np.sum(self.episodestats.galive[:,3:6],axis = 1)[:,None])
                genderlabel = 'naiset'
            if figname is not None:
                self.plot_states(empstate_ratio,ylabel = self.labels['osuus tilassa x'].format(genderlabel),stack = True,figname = figname+'_stack')
            else:
                self.plot_states(empstate_ratio,ylabel = self.labels['osuus tilassa x'].format(genderlabel),stack = True)

            if self.version in self.complex_models:
                self.plot_states(empstate_ratio,ylabel = self.labels['osuus tilassa x'].format(genderlabel),ylimit = 20,stack = False)
                self.plot_states(empstate_ratio,ylabel = self.labels['osuus tilassa x'].format(genderlabel),parent = True,stack = False)
                self.plot_states(empstate_ratio,ylabel = self.labels['osuus tilassa x'].format(genderlabel),unemp = True,stack = False)

            if figname is not None:
                self.plot_states(empstate_ratio,ylabel = self.labels['osuus tilassa x'].format(genderlabel),start_from = 60,stack = True,figname = figname+'_stack60')
            else:
                self.plot_states(empstate_ratio,ylabel = self.labels['osuus tilassa x'].format(genderlabel),start_from = 60,stack = True)

    def plot_emp_by_group(self,figname = None):
        '''
        Tarpeen?
        '''
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        for g in range(self.n_groups):
            empstate_ratio = 100*self.episodestats.gempstate[:,:,g]/np.maximum(1,self.episodestats.galive[:,g])[:,None]
            genderlabel = str(g)

            if figname is not None:
                self.plot_states(empstate_ratio,ylabel = self.labels['osuus tilassa x'].format(genderlabel),stack = True,figname = figname+'_stack')
            else:
                self.plot_states(empstate_ratio,ylabel = self.labels['osuus tilassa x'].format(genderlabel),stack = True)

            if self.version in self.complex_models:
                self.plot_states(empstate_ratio,ylabel = self.labels['osuus tilassa x'].format(genderlabel),ylimit = 20,stack = False)
                self.plot_states(empstate_ratio,ylabel = self.labels['osuus tilassa x'].format(genderlabel),parent = True,stack = False)
                self.plot_states(empstate_ratio,ylabel = self.labels['osuus tilassa x'].format(genderlabel),unemp = True,stack = False)

            if figname is not None:
                self.plot_states(empstate_ratio,ylabel = self.labels['osuus tilassa x'].format(genderlabel),start_from = 60,stack = True,figname = figname+'_stack60')
            else:
                self.plot_states(empstate_ratio,ylabel = self.labels['osuus tilassa x'].format(genderlabel),start_from = 60,stack = True)                

    def plot_parents_in_work(self,ax = None):
        '''Äitiysvapaalla (tila 5) ja isyysvapaalla (6) työsuhteesta olevien osuus iän mukaan.'''
        empstate_ratio = 100*self.episodestats.empstate/self.episodestats.alive
        self.plot_y(empstate_ratio[:,5],label = 'äitiysvapaa, työsuhde (5)',show_legend = True,
            ylabel = self.labels['ratio'],y2 = empstate_ratio[:,6],label2 = 'isyysvapaa, työsuhde (6)',ax = ax)

    def plot_spouses(self,figname = None):
        '''Puolisoiden osuus | parisuhteessa ryhmittäin (vaatii save_pop) kahden paneelin kuviona.'''
        if not self.episodestats.save_pop:
            self.plot_spouse(figname = figname)
            return
        fig,axs = plt.subplots(1,2,figsize = (14,5))
        self.plot_spouse(ax = axs[0])
        axs[0].set_title('Puolisoiden osuus' if self.language == 'Finnish' else 'Share with spouse')
        self.plot_spouse_group(ax = axs[1])
        plt.tight_layout()
        if figname is not None:
            plt.savefig(figname+'spouses_ryhmat.'+self.figformat, format = self.figformat, bbox_inches = 'tight')
        plt.show()

    def plot_spouse(self,figname = None,grayscale = False,ax = None):
        demog2 = self.empstats.get_demog()
        scalex = demog2/self.episodestats.alive*self.timestep
        #min_cage = self.episodestats.map_age(start)
        #max_cage = self.episodestats.map_age(end)+1

        x = np.linspace(self.min_age,self.max_age,self.n_time)
        puolisoita = np.sum(self.episodestats.infostats_puoliso,axis = 1,keepdims = True)
        women,men = self.episodestats.comp_genders()
        spouseratio = puolisoita/self.episodestats.alive
        n_spouses = np.sum(puolisoita*scalex)*0.5
        av_spouseratio = np.mean(spouseratio)

        print(f'Naisia {women:.0f} miehiä {men:.0f}')
        print(f'Aviopareja {n_spouses:.0f}, osuus kaikista {av_spouseratio:.2f}')
            
        if figname is not None:
            fname = figname+'spouses.'+self.figformat
        else:
            fname = None

        self.plot_y(spouseratio,ylabel = self.labels['spouses'],figname = fname,ax = ax)

        if self.episodestats.save_pop:
            print(self.episodestats.comp_family_matrix())

    def plot_spouse_group(self,figname = None,min_age = 25,max_age = 64,ax = None):
        '''
        Parisuhteessa (avo- tai avioliitossa) olevien osuus iän mukaan sosioekonomisissa ryhmissä.
        Vaatii save_pop-datan, koska infostats_puoliso ei erottele ryhmiä. Kuolleet jäävät pois.
        Jos ax annetaan, piirretään siihen (legenda kuvan sisään, ei show/savefig).
        '''
        noshow = ax is not None
        if ax is None:
            fig,ax = plt.subplots(figsize = (9,5))
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        alive = (self.episodestats.popempstate!=15) & (self.episodestats.popempstate!=18) # ei kuollut eikä ulkomailla
        pari = (self.episodestats.infostats_pop_puoliso>0) & alive
        ryhmat = self.episodestats.infostats_group[:,0]
        ikavali = (x>=min_age) & (x<max_age+1)
        colors = ('tab:blue','tab:orange','tab:green')
        if self.language== 'Finnish':
            ylabel,otsikko = 'Parisuhteessa [%]','Parisuhteessa {}-{}-vuotiaista'.format(min_age,max_age)
        else:
            ylabel,otsikko = 'Partnered [%]','Partnered, ages {}-{}'.format(min_age,max_age)

        print(otsikko)
        for group in range(self.n_groups):
            henkilot = ryhmat==group
            elossa = np.sum(alive[:,henkilot],axis = 1)
            with np.errstate(divide = 'ignore',invalid = 'ignore'):
                osuus = 100*np.sum(pari[:,henkilot],axis = 1)/elossa
            leg = '{} group {}'.format(self.labels['Miehet'] if group<3 else self.labels['Naiset'],group)
            ax.plot(x,osuus,color = colors[group%3],ls = '-' if group<3 else '--',label = leg)
            ka = 100*np.sum(pari[ikavali][:,henkilot])/max(1,np.sum(alive[ikavali][:,henkilot]))
            print('  {}: {:.1f} % (henkilöitä {})'.format(leg,ka,int(np.sum(henkilot))))

        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel(ylabel)
        ax.set_ylim(0,100)
        ax.set_title(otsikko)
        if noshow:
            ax.legend(fontsize = 8)
            return
        ax.legend(bbox_to_anchor = (1.05, 1), loc = 2, borderaxespad = 0.)
        if figname is not None:
            plt.savefig(figname+'spouses_ryhmat.'+self.figformat, format = self.figformat, bbox_inches = 'tight')

        plt.show()

    def plot_singles(self,figname = None,ax = None):
        '''
        Sinkkujen ja parien työllisyysaste iän mukaan
        '''
        if ax is None:
            fig,ax = plt.subplots()
            show = True
        else:
            show = False

        x = np.linspace(self.min_age,self.max_age,self.n_time)
        # infostats_puoliso sisältää elossa olevat parisuhteessa tiloittain, loput elossa olevista ovat sinkkuja
        parit = self.episodestats.infostats_puoliso
        sinkut = self.episodestats.empstate-parit
        parit_alive = np.sum(parit,axis = 1,keepdims = True)
        sinkut_alive = self.episodestats.alive-parit_alive
        with np.errstate(divide = 'ignore',invalid = 'ignore'):
            tyollisyysaste_parit,_,_,_ = self.episodestats.comp_empratios(parit,parit_alive,unempratio = False)
            tyollisyysaste_sinkut,_,_,_ = self.episodestats.comp_empratios(sinkut,sinkut_alive,unempratio = False)

        if self.language== 'Finnish':
            label_sinkut,label_parit = 'sinkut','parit'
        else:
            label_sinkut,label_parit = 'singles','couples'

        havainto = self.empstats.emp_stats_family(g = 0)
        line, = ax.plot(x,tyollisyysaste_sinkut,label = label_sinkut)
        self.plot_family_stat(ax,havainto['sinkut'],label_sinkut,line.get_color())
        line, = ax.plot(x,tyollisyysaste_parit,label = label_parit)
        self.plot_family_stat(ax,havainto['parit'],label_parit,line.get_color())
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel(self.labels['tyollisyysaste %'])
        ax.legend()
        if figname is not None:
            plt.savefig(figname+'tyollisyysaste_sinkut.'+self.figformat, format = self.figformat)

        if show:
            plt.show()

    def plot_singles_gender(self,figname = None,ax = None):
        '''
        Sinkkujen ja parien työllisyysaste iän mukaan sukupuolittain. Vaatii save_pop-datan,
        koska infostats_puoliso ei erottele sukupuolia.
        '''
        if ax is None:
            fig,ax = plt.subplots()
            show = True
        else:
            show = False

        x = np.linspace(self.min_age,self.max_age,self.n_time)
        if self.language== 'Finnish':
            label_sinkut,label_parit = 'sinkut','parit'
        else:
            label_sinkut,label_parit = 'singles','couples'

        for gender,leg,color,g_stat in ((0,self.labels['Miehet'],'darkgray',2),(1,self.labels['Naiset'],'black',1)):
            # miehet parillisilla ja naiset parittomilla pop-indekseillä
            tyollisyysaste_sinkut,tyollisyysaste_parit = self.comp_singles_empratios(slice(gender,None,2))
            havainto = self.empstats.emp_stats_family(g = g_stat)
            self.plot_family_stat(ax,havainto['sinkut'],'{} {}'.format(leg,label_sinkut),color,ls = '-.')
            self.plot_family_stat(ax,havainto['parit'],'{} {}'.format(leg,label_parit),color)

            ax.plot(x,tyollisyysaste_sinkut,color = color,ls = '--',label = '{} {}'.format(leg,label_sinkut))
            ax.plot(x,tyollisyysaste_parit,color = color,label = '{} {}'.format(leg,label_parit))

        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel(self.labels['tyollisyysaste %'])
        ax.legend(bbox_to_anchor = (1.05, 1), loc = 2, borderaxespad = 0.)
        if figname is not None:
            plt.savefig(figname+'tyollisyysaste_sinkut_spk.'+self.figformat, format = self.figformat, bbox_inches = 'tight')

        if show:
            plt.show()

    def plot_singles_group(self,figname = None):
        '''
        Sinkkujen ja parien työllisyysaste iän mukaan ryhmittäin. Vaatii save_pop-datan,
        koska infostats_puoliso ei erottele ryhmiä.
        '''
        fig,axes = plt.subplots(2,3,sharex = True,sharey = True,figsize = (12,7))
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        if self.language== 'Finnish':
            label_sinkut,label_parit = 'sinkut','parit'
        else:
            label_sinkut,label_parit = 'singles','couples'

        ryhmat = self.episodestats.infostats_group[:,0]
        for group,ax in enumerate(axes.ravel()):
            tyollisyysaste_sinkut,tyollisyysaste_parit = self.comp_singles_empratios(ryhmat==group)
            leg = self.labels['Miehet'] if group<3 else self.labels['Naiset']
            havainto = self.empstats.emp_stats_family(g = 2 if group<3 else 1) # tilasto vain sukupuolittain
            line, = ax.plot(x,tyollisyysaste_sinkut,label = label_sinkut)
            self.plot_family_stat(ax,havainto['sinkut'],label_sinkut,line.get_color())
            line, = ax.plot(x,tyollisyysaste_parit,label = label_parit)
            self.plot_family_stat(ax,havainto['parit'],label_parit,line.get_color())
            ax.set_title('{} group {}'.format(leg,group))

        for ax in axes[1,:]:
            ax.set_xlabel(self.labels['age'])
        for ax in axes[:,0]:
            ax.set_ylabel(self.labels['tyollisyysaste %'])
        axes[0,0].legend()
        if figname is not None:
            plt.savefig(figname+'tyollisyysaste_sinkut_ryhmat.'+self.figformat, format = self.figformat)

        plt.show()

    def plot_family_stat(self,ax,osuus,label,color,ls = ':'):
        '''
        Tilastokeskuksen 18-64-vuotiaiden työllisyysaste (emp_stats_family) vaakaviivana: ikäkohtaista tilastoa ei ole
        '''
        ax.plot([18,64],[100*osuus,100*osuus],ls = ls,color = color,label = '{} {}, {:.0f} %'.format(self.labels['havainto'],label,100*osuus))

    def comp_singles_empratios(self,henkilot):
        '''
        Sinkkujen ja parien työllisyysaste iän mukaan pop-datan henkilöille (indeksi tai maski).
        Mukana vain Suomessa elossa olevat: kuolleet (15) ja ulkomailla asuvat (ABROAD) eivät ole sinkkuja eivätkä
        pareja. Maahanmuuttajien rivit ennen saapumista ovat tilassa 15, joten nekin jäävät pois.
        Parisuhde infostats_pop_puoliso-tiedosta (kirjataan vain Suomessa elossa oleville).
        '''
        emp = self.episodestats.popempstate[:,henkilot]
        suomessa = emp!=15
        abroad = getattr(self.episodestats,'ABROAD',None)
        if abroad is not None:
            suomessa &= emp!=abroad
        pari = self.episodestats.infostats_pop_puoliso[:,henkilot]>0
        pw = self.episodestats.get_pop_weights()[:,henkilot]

        return self.comp_mask_empratios(emp,suomessa & ~pari,pw),self.comp_mask_empratios(emp,suomessa & pari,pw)

    def comp_mask_empratios(self,emp,mask,pw):
        '''
        Työllisyysaste iän mukaan niille pop-datan henkilöille, joille mask (aika,henkilö) on tosi. Kuolleet ja
        ulkomailla asuvat (tilastotila ABROAD) jäävät pois; ulkomailla asuvien parisuhdetietoa ei kirjata, joten
        muuten he näkyisivät työttöminä sinkkuina. pw: henkilöiden ryhmäpainot (aika,henkilö), get_pop_weights().
        '''
        T,N = emp.shape[0],self.episodestats.empstate.shape[1]
        solu = np.arange(T)[:,None]*N+emp.astype(int)
        lkm = np.bincount(solu.ravel(),weights = (mask*pw).ravel(),minlength = T*N).reshape(T,N) # painotettu määrä tiloittain
        pois = [s for s in (15,getattr(self.episodestats,'ABROAD',None)) if s is not None and s < lkm.shape[1]]
        alive = np.sum(np.delete(lkm,pois,axis = 1),axis = 1,keepdims = True)
        with np.errstate(divide = 'ignore',invalid = 'ignore'):
            tyollisyysaste,_,_,_ = self.episodestats.comp_empratios(lkm,alive,unempratio = False)

        return tyollisyysaste

    def comp_parent_masks(self,lapsen_ika = 18):
        '''
        Lapsiperheiden vanhemmat (vähintään yksi alle lapsen_ika-vuotias lapsi; 3, 7 tai 18) miehille ja naisille. Pariskunnan lapset ovat
        yhteisiä; yksin asuvien lapset ovat naisen kotitaloudessa, ellei nainen ole kuollut (kuten add_v12:ssa).
        Palauttaa maskit (aika,henkilö): yksinhuoltajat m,n ja parisuhteessa olevat vanhemmat.
        '''
        emp = self.episodestats.popempstate
        m_alive = (emp[:,0::2]!=15) & (emp[:,0::2]!=18) # ei kuollut eikä ulkomailla
        n_alive = (emp[:,1::2]!=15) & (emp[:,1::2]!=18)
        lapsia = getattr(self.episodestats,f'infostats_pop_children_under{lapsen_ika}')[:,0::2]>0
        pari = (self.episodestats.infostats_pop_puoliso[:,0::2]>0) & m_alive & n_alive

        return lapsia & m_alive & ~n_alive & ~pari,lapsia & n_alive & ~pari,lapsia & pari

    def plot_parents(self,figname = None):
        '''
        Lapsiperheiden vanhempien työllisyysaste iän mukaan: yksinhuoltajat ja parisuhteessa olevat,
        kaikki ja sukupuolittain. Vaatii save_pop-datan.
        '''
        fig,axes = plt.subplots(1,2,sharey = True,figsize = (11,4.5))
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        if self.language== 'Finnish':
            label_yh,label_pari = 'yksinhuoltajat','parisuhteessa'
        else:
            label_yh,label_pari = 'lone parents','partnered'

        emp_m,emp_n = self.episodestats.popempstate[:,0::2],self.episodestats.popempstate[:,1::2]
        yh_m,yh_n,pari = self.comp_parent_masks()
        emp_kaikki = np.concatenate((emp_m,emp_n),axis = 1)
        pw = self.episodestats.get_pop_weights()
        pw_m,pw_n = pw[:,0::2],pw[:,1::2]
        pw_kaikki = np.concatenate((pw_m,pw_n),axis = 1)
        havainto,havainto_m,havainto_n = [self.empstats.emp_stats_family(g = g) for g in (0,2,1)]
        line, = axes[0].plot(x,self.comp_mask_empratios(emp_kaikki,np.concatenate((yh_m,yh_n),axis = 1),pw_kaikki),label = label_yh)
        self.plot_family_stat(axes[0],havainto['yksinhuoltajat'],label_yh,line.get_color())
        line, = axes[0].plot(x,self.comp_mask_empratios(emp_kaikki,np.concatenate((pari,pari),axis = 1),pw_kaikki),label = label_pari)
        self.plot_family_stat(axes[0],havainto['parit_lapsia'],label_pari,line.get_color())
        # miesyksinhuoltajia on vain, jos nainen on kuollut, joten heitä ei piirretä erikseen
        axes[1].plot(x,self.comp_mask_empratios(emp_n,yh_n,pw_n),color = 'black',ls = '--',label = '{} {}'.format(self.labels['Naiset'],label_yh))
        axes[1].plot(x,self.comp_mask_empratios(emp_n,pari,pw_n),color = 'black',label = '{} {}'.format(self.labels['Naiset'],label_pari))
        axes[1].plot(x,self.comp_mask_empratios(emp_m,pari,pw_m),color = 'darkgray',label = '{} {}'.format(self.labels['Miehet'],label_pari))
        self.plot_family_stat(axes[1],havainto_n['yksinhuoltajat'],'{} {}'.format(self.labels['Naiset'],label_yh),'black',ls = '-.')
        self.plot_family_stat(axes[1],havainto_n['parit_lapsia'],'{} {}'.format(self.labels['Naiset'],label_pari),'black')
        self.plot_family_stat(axes[1],havainto_m['parit_lapsia'],'{} {}'.format(self.labels['Miehet'],label_pari),'darkgray')
        for ax in axes:
            ax.set_xlabel(self.labels['age'])
            ax.set_xlim(self.min_age,65)
            ax.legend(fontsize = 'x-small')
        axes[0].set_ylabel(self.labels['tyollisyysaste %'])
        if figname is not None:
            plt.savefig(figname+'tyollisyysaste_lapsiperheet.'+self.figformat, format = self.figformat)

        plt.show()

    def _unemp_ylabel(self,unempratio):
        '''Y-akselin otsikko: työttömyysaste (unempratio = True) tai työttömien osuus väestöstä.'''
        return self.labels['tyottomyysaste'] if unempratio else self.labels['tyottomien osuus']

    def _unemp_title(self,unempratio,ka = None):
        '''
        Paneelin otsikko, valinnaisesti keskiarvon kanssa. ka on luku tai pari (malli, havainto), kuten
        _unemp_avg palauttaa (18-64-vuotiaat, väestöpainotettu).
        '''
        if self.language == 'Finnish':
            t = 'Työttömyysaste' if unempratio else 'Työttömien osuus väestöstä'
        else:
            t = 'Unemployment rate' if unempratio else 'Proportion of unemployed'
        if ka is not None:
            try:
                if np.ndim(ka) == 0 or np.size(ka) == 1:
                    t += ' (ka {:.1f} %)'.format(float(np.squeeze(ka)))
                else:
                    malli,havainto = (float(v) for v in ka)
                    if self.language == 'Finnish':
                        t += '\n18-64 v: malli {:.1f} %, havainto {:.1f} %'.format(malli,havainto)
                    else:
                        t += '\nages 18-64: model {:.1f} %, observed {:.1f} %'.format(malli,havainto)
            except (TypeError,ValueError):
                pass
        return t

    def _unemp_avg(self,unempratio,min_age = 18,max_age = 64):
        '''
        Väestöpainotettu keskimääräinen työttömyysaste (unempratio) tai työttömien osuus väestöstä iässä
        min_age..max_age: malli ja työssäkäyntitilasto. Mallin ikäryhmät painotetaan väestöllä (get_demog), joten
        simuloitujen henkilöiden ikärakenne (esim. maahanmuuttajat) ei vaikuta. Palauttaa (malli, havainto) prosentteina.
        '''
        e = self.episodestats
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        k = (x >= min_age) & (x < max_age+1)
        demog = np.squeeze(self.empstats.get_demog()).astype(float)
        alive = np.squeeze(e.alive).astype(float)
        w = np.where(alive > 0,demog/np.maximum(alive,1.0),0.0)
        emp = e.empstate
        unemp = np.sum(emp[:,[0,4,13]],axis = 1)
        nimittaja = np.squeeze(e.comp_workforce(emp,e.alive)) if unempratio else alive
        malli = 100*np.sum((unemp*w)[k])/np.sum((nimittaja*w)[k])
        u_obs = np.asarray(self.empstats.unemp_stats(g = 0,tyossakayntitutkimus = True),dtype = float)
        if unempratio:
            e_obs = np.asarray(self.empstats.emp_stats(g = 0,tyossakayntitutkimus = True),dtype = float)
            ok = k & np.isfinite(u_obs) & np.isfinite(e_obs)
            havainto = 100*np.sum((u_obs*demog)[ok])/np.sum(((u_obs+e_obs)*demog)[ok])
        else:
            ok = k & np.isfinite(u_obs)
            havainto = 100*np.sum((u_obs*demog)[ok])/np.sum(demog[ok])
        return malli,havainto

    def _unemp_all_data(self,unempratio):
        '''Mallin työttömyysaste/-osuus ja havainnot (työvoimatutkimus, työssäkäyntitilasto).'''
        _,_,tyottomyysaste,_ = self.episodestats.comp_empratios(self.episodestats.empstate,self.episodestats.alive,unempratio = unempratio)
        ka = self._unemp_avg(unempratio)
        if unempratio:
            tvt = 100*self.empstats.unempratio_stats(g = 0,tyossakayntitutkimus = False)
            tkt = 100*self.empstats.unempratio_stats(g = 0,tyossakayntitutkimus = True)
        else:
            tvt = 100*self.empstats.unemp_stats(g = 0,tyossakayntitutkimus = False)
            tkt = 100*self.empstats.unemp_stats(g = 0,tyossakayntitutkimus = True)
        return tyottomyysaste,ka,tvt,tkt

    def _unemp_all_ax(self,ax,unempratio,tyovoimatutkimus = False):
        '''Koko väestön työttömyys: malli ja havainnot.'''
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        tyottomyysaste,ka,tvt,tkt = self._unemp_all_data(unempratio)
        ax.plot(x,tyottomyysaste,label = self.labels['malli'])
        if tyovoimatutkimus:
            ax.plot(x,tvt,ls = '--',label = self.labels['havainto']+',työvoimatutkimus')
        ax.plot(x,tkt,ls = '--',label = self.labels['havainto']+',työssäkäyntitutkimus')
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel(self._unemp_ylabel(unempratio))
        ax.set_title(self._unemp_title(unempratio,ka))
        ax.legend()

    def _unemp_all_stack_ax(self,ax,unempratio,grayscale = False,tyovoimatutkimus = False):
        '''Koko väestön työttömyys pinta-alana, havainnot viivoina.'''
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        tyottomyysaste,ka,tvt,tkt = self._unemp_all_data(unempratio)
        if tyovoimatutkimus:
            ax.plot(x,tvt,label = self.labels['havainto']+',työvoimatutkimus')
        ax.plot(x,tkt,label = self.labels['havainto']+',työssäkäyntitutkimus')
        ax.legend()
        if grayscale:
            pal = sns.light_palette("black", 8, reverse = True)
        else:
            pal = sns.color_palette("hls", self.n_employment)  # hls, husl, cubehelix
        ax.stackplot(x,tyottomyysaste,colors = pal)
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel(self._unemp_ylabel(unempratio))
        ax.set_title(self._unemp_title(unempratio,ka))

    def _unemp_gender_ax(self,ax,unempratio):
        '''Työttömyys sukupuolittain: malli ja havainnot.'''
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        for leg,color,gendertext in (('Miehet','darkgray','men'),('Naiset','black','women')):
            _,_,tyottomyysaste,_ = self.episodestats.comp_empratios_gender(unempratio = unempratio,gender = gendertext)
            ax.plot(x,tyottomyysaste,color = color,label = '{} {}'.format(self.labels['malli'],leg))
        if self.version in self.complex_models:
            stats = self.empstats.unempratio_stats if unempratio else self.empstats.unemp_stats
            ax.plot(x,100*stats(g = 1,tyossakayntitutkimus = True),ls = '--',label = self.labels['havainto, naiset'])
            ax.plot(x,100*stats(g = 2,tyossakayntitutkimus = True),ls = '--',label = self.labels['havainto, miehet'])
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel(self._unemp_ylabel(unempratio))
        ax.set_title(self._unemp_title(unempratio)+(', sukupuolittain' if self.language == 'Finnish' else ', by gender'))
        ax.legend()

    def _unemp_group_ax(self,ax,unempratio):
        '''Työttömyys ryhmittäin: malli ja havainnot sukupuolittain.'''
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        for g in range(self.n_groups):
            _,_,tyottomyysaste,_ = self.episodestats.comp_empratios_groups(unempratio = unempratio,g = g)
            ax.plot(x,tyottomyysaste,label = 'ryhmä {}'.format(g))
        if self.version in self.complex_models:
            stats = self.empstats.unempratio_stats if unempratio else self.empstats.unemp_stats
            ax.plot(x,100*stats(g = 1,tyossakayntitutkimus = True),ls = '--',label = self.labels['havainto, naiset'])
            ax.plot(x,100*stats(g = 2,tyossakayntitutkimus = True),ls = '--',label = self.labels['havainto, miehet'])
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel(self._unemp_ylabel(unempratio))
        ax.set_title(self._unemp_title(unempratio)+(', ryhmittäin' if self.language == 'Finnish' else ', by group'))
        ax.legend(fontsize = 8)

    def _unemp_pair(self,draw,figname = None,suffix = ''):
        '''Kahden paneelin kuvio: vasemmalla työttömyysaste, oikealla työttömien osuus väestöstä.'''
        fig,axs = plt.subplots(1,2,figsize = (14,5))
        draw(axs[0],True)
        draw(axs[1],False)
        plt.tight_layout()
        if figname is not None:
            plt.savefig(figname+'tyottomyysaste'+suffix+'.'+self.figformat, format = self.figformat)
        plt.show()

    def plot_unemp_all(self,unempratio = None,figname = None,grayscale = False,tyovoimatutkimus = False):
        '''
        Koko väestön työttömyys pareittain (vasemmalla työttömyysaste, oikealla työttömien osuus väestöstä):
        ensin malli ja havainnot viivoina, sitten malli pinta-alana. unempratio säilytetty yhteensopivuuden vuoksi.
        '''
        self._unemp_pair(lambda ax,ur: self._unemp_all_ax(ax,ur,tyovoimatutkimus = tyovoimatutkimus),figname = figname)
        self._unemp_pair(lambda ax,ur: self._unemp_all_stack_ax(ax,ur,grayscale = grayscale,tyovoimatutkimus = tyovoimatutkimus),
                         figname = figname,suffix = '_stack')

    def plot_unemp_gender(self,unempratio = None,figname = None,grayscale = False,tyovoimatutkimus = False):
        '''Työttömyys sukupuolittain pareittain (työttömyysaste | työttömien osuus väestöstä).'''
        self._unemp_pair(self._unemp_gender_ax,figname = figname,suffix = '_spk')

    def plot_unemp_group(self,unempratio = None,figname = None,grayscale = False,tyovoimatutkimus = False):
        '''Työttömyys ryhmittäin pareittain (työttömyysaste | työttömien osuus väestöstä).'''
        self._unemp_pair(self._unemp_group_ax,figname = figname,suffix = '_ryhmat')

    def plot_unemp(self,unempratio = None,figname = None,grayscale = False,tyovoimatutkimus = False):
        '''Kaikki työttömyyskuviot pareittain: koko väestö, sukupuolittain ja ryhmittäin.'''
        self.plot_unemp_all(figname = figname,grayscale = grayscale,tyovoimatutkimus = tyovoimatutkimus)
        self.plot_unemp_gender(figname = figname)
        self.plot_unemp_group(figname = figname)

    def plot_parttime_ratio(self,grayscale = True,figname = None,ax = None):
        '''
        Plottaa osatyötä tekevien osuus väestöstö. Jos ax annetaan, piirretään siihen (ei show/savefig).
        '''
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        labeli2 = 'Osatyötä tekevien osuus'
        noshow = ax is not None
        if ax is None:
            fig,ax = plt.subplots()
        for gender in range(2):
            if gender== 0:
                leg = 'Miehet'
                g = 'men'
                pstyle = '-'
            else:
                g = 'women'
                leg = 'Naiset'
                pstyle = ''

            tyollisyysaste,osatyoaste,tyottomyysaste,ka_tyottomyysaste = self.episodestats.comp_empratios_gender(gender = g,unempratio = False)

            ax.plot(x,osatyoaste,'{}'.format(pstyle),label = '{} {}'.format(labeli2,leg))


        o_x,m_osatyo,f_osatyo = self.empstats.stats_parttimework()
        if grayscale:
            ax.plot(o_x,f_osatyo,ls = '--',label = self.labels['havainto, naiset'])
            ax.plot(o_x,m_osatyo,ls = '--',label = self.labels['havainto, miehet'])
        else:
            ax.plot(o_x,f_osatyo,label = self.labels['havainto, naiset'])
            ax.plot(o_x,m_osatyo,label = self.labels['havainto, miehet'])
        labeli = 'osatyöaste '#+str(ka_tyottomyysaste)
        ylabeli = 'Osatyön osuus työnteosta [%]'

        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel(ylabeli)
        ax.set_title('Osatyön osuus')
        if False:
            ax.legend(bbox_to_anchor = (1.05, 1), loc = 2, borderaxespad = 0.)
        else:
            ax.legend(fontsize = 8)
        if noshow:
            return
        if figname is not None:
            plt.savefig(figname+'osatyoaste_spk.'+self.figformat, format = self.figformat)
        plt.show()


    def plot_unemp_shares(self,ax=None,empstate=None,alive=None,legend_infig=True):
        if empstate is None:
            empstate_ratio = 100*self.episodestats.empstate/self.episodestats.alive
        else:
            empstate_ratio = 100*empstate/alive
        self.plot_states(empstate_ratio,ylabel = 'Osuus tilassa [%]',onlyunemp = True,stack = True,ax=ax,legend_infig=legend_infig,end_at=70,show_legend=False)

    def plot_gender_emp(self,grayscale = False,figname = None,cc = None,diff = None,label1 = '',label2 = '',ax=None):
        if ax is None:
            fig,ax = plt.subplots()
            show = True
        else:
            show = False

        if grayscale:
            lstyle = '--'
        else:
            lstyle = '--'

        for gender in range(2):
            if gender== 0:
                leg = self.labels['Miehet']
                color = 'darkgray'
                gender = 'men'
            else:
                leg = self.labels['Naiset']
                color = 'black'
                gender = 'women'

            #tyollisyysaste,osatyoaste,tyottomyysaste,ka_tyottomyysaste = self.episodestats.comp_empratios(gempstate,alive)
            tyollisyysaste,osatyoaste,tyottomyysaste,ka_tyottomyysaste = self.episodestats.comp_empratios_gender(unempratio = True,gender = gender)

            if diff and cc is not None:
                x = np.linspace(self.min_age,self.max_age,self.n_time)
                tyollisyysaste2,osatyoaste,tyottomyysaste,ka_tyottomyysaste = cc.episodestats.comp_empratios_gender(unempratio = True,gender = gender)
                ax.plot(x,tyollisyysaste-tyollisyysaste2,color = color,label = '{} {} {}'.format(self.labels['tyollisyysaste %'],leg,label1+' - '+label2))
            else:
                if cc is not None:
                    x = np.linspace(self.min_age,self.max_age,self.n_time)
                    ax.plot(x,tyollisyysaste,color = color,label = '{} {} {}'.format(self.labels['tyollisyysaste %'],leg,label1))
                    tyollisyysaste,osatyoaste,tyottomyysaste,ka_tyottomyysaste = cc.episodestats.comp_empratios_gender(unempratio = True,gender = gender)
                    ax.plot(x,tyollisyysaste,color = color,ls = '-.',label = '{} {} {}'.format(self.labels['tyollisyysaste %'],leg,label2))
                else:
                    x = np.linspace(self.min_age,self.max_age,self.n_time)
                    ax.plot(x,tyollisyysaste,color = color,label = '{} {}'.format(self.labels['tyollisyysaste %'],leg))

        if not diff:
            emp_statsratio = 100*self.empstats.emp_stats(g = 2)
            ax.plot(x,emp_statsratio,ls = lstyle,color = 'darkgray',label = self.labels['havainto, miehet'])
            emp_statsratio = 100*self.empstats.emp_stats(g = 1)
            ax.plot(x,emp_statsratio,ls = lstyle,color = 'black',label = self.labels['havainto, naiset'])

        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel(self.labels['ratio'])
        if False:
            ax.legend(bbox_to_anchor = (1.05, 1), loc = 2, borderaxespad = 0.)
        else:
            ax.legend()
        if figname is not None:
            plt.savefig(figname+'tyollisyysaste_spk.'+self.figformat, format = self.figformat)

        if show:
            plt.show()
        
    def plot_group_emp(self,grayscale = False,figname = None,ax = None):
        '''Työllisyysaste ryhmittäin ja havainnot sukupuolittain. Jos ax annetaan, ei show/savefig.'''
        noshow = ax is not None
        if ax is None:
            fig,ax = plt.subplots()
        if grayscale:
            lstyle = '--'
        else:
            lstyle = '--'

        for group in range(self.n_groups):
            if group<3:
                leg = self.labels['Miehet']+' group '+str(group)
                color = 'darkgray'
            else:
                leg = self.labels['Naiset']+' group '+str(group)
                color = 'black'

            tyollisyysaste,osatyoaste,tyottomyysaste,ka_tyottomyysaste = self.episodestats.comp_empratios_groups(unempratio = True,g = group)
            #tyollisyysaste,osatyoaste,tyottomyysaste,ka_tyottomyysaste = self.episodestats.comp_empratios(gempstate,alive)

            x = np.linspace(self.min_age,self.max_age,self.n_time)
            ax.plot(x,tyollisyysaste,label = '{} {}'.format(self.labels['tyollisyysaste %'],leg)) #color = color,

        emp_statsratio = 100*self.empstats.emp_stats(g = 2)
        ax.plot(x,emp_statsratio,ls = lstyle,color = 'darkgray',label = self.labels['havainto, miehet'])
        emp_statsratio = 100*self.empstats.emp_stats(g = 1)
        ax.plot(x,emp_statsratio,ls = lstyle,color = 'black',label = self.labels['havainto, naiset'])
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel(self.labels['ratio'])
        if True:
            ax.legend(bbox_to_anchor = (1.05, 1), loc = 2, borderaxespad = 0.)
        else:
            ax.legend()
        if noshow:
            return
        if figname is not None:
            plt.savefig(figname+'tyollisyysaste_ryhmat.'+self.figformat, format = self.figformat, bbox_inches = 'tight')

        plt.show()
        
    def plot_pensions(self):
        '''Tuleva eläke | alkanut eläke tiloittain kahden paneelin kuviona.'''
        if self.version in self.complex_models:
            self.plot_pair(lambda ax: self.plot_states(self.episodestats.stat_pension,ylabel = 'Tuleva eläke [e/v]',stack = False,show_legend = False,ax = ax),
                           lambda ax: self.plot_states(self.episodestats.stat_paidpension,ylabel = 'Alkanut eläke [e/v]',stack = False,ax = ax),
                           titles = ('Tuleva eläke tiloittain','Alkanut eläke tiloittain'))

    def plot_career(self):
        if self.version in self.complex_models:
            self.plot_states(self.episodestats.stat_tyoura,ylabel = 'Työuran pituus [v]',stack = False)

    def plot_ratiostates(self,statistic,ylabel = '',ylimit = None, show_legend = True, parent = False,work60 = False,\
                         unemp = False,stack = False,no_ve = False,figname = None,emp = False,oa_unemp = False,\
                         add_student = True,start_from = None,end_at = None,ax = None):
        self.plot_states(statistic/self.episodestats.empstate[:statistic.shape[0],:statistic.shape[1]],ylabel = ylabel,ylimit = ylimit,no_ve = no_ve,\
                        show_legend = show_legend,parent = parent,unemp = unemp,add_student = add_student,\
                        stack = stack,figname = figname,emp = emp,oa_unemp = oa_unemp,work60 = work60,start_from = start_from,end_at = end_at,ax = ax)

    def count_putki(self,emps = None):
        if emps is None:
            piped = np.reshape(self.episodestats.empstate[:,4],(self.episodestats.empstate[:,4].shape[0],1))
            demog2 = self.empstats.get_demog()
            putkessa = self.timestep*np.nansum(piped[1:]/self.episodestats.alive[1:]*demog2[1:])
            return putkessa
        else:
            piped = np.reshape(emps[:,4],(emps[:,4].shape[0],1))
            demog2 = self.empstats.get_demog()
            alive = np.sum(emps,axis = 1,keepdims = True)
            putkessa = self.timestep*np.nansum(piped[1:]/alive[1:]*demog2[1:])
            return putkessa

    def plot_y(self,y1,y2 = None,y3 = None,y4 = None,label = '',ylabel = '',label2 = None,label3 = None,label4 = None,
            ylimit = None,show_legend = False,start_from = None,end_at = None,figname = None,
            yminlim = None,ymaxlim = None,grayscale = False,title = None,reverse = False, max_age = None,ax = None):
        '''
        Viivakuvio 1-4 sarjasta iän mukaan. Jos ax annetaan, piirretään siihen (legenda kuvan sisään, ei show/savefig).
        '''
        if max_age is None:
            max_age = self.max_age

        noshow = ax is not None
        if ax is None:
            fig,ax = plt.subplots()
        if start_from is None:
            start_from = self.min_age

        if end_at is None:
            end_at = max_age
        y1 = y1[self.map_age(start_from):self.map_age(end_at)]
        x = start_from+np.arange(y1.shape[0])*self.timestep
        if y2 is not None:
            y2 = y2[self.map_age(start_from):self.map_age(end_at)]
        if y3 is not None:
            y3 = y3[self.map_age(start_from):self.map_age(end_at)]
        if y4 is not None:
            y4 = y4[self.map_age(start_from):self.map_age(end_at)]

        if grayscale:
            pal = sns.light_palette("black", 8, reverse = True)
        else:
            pal = sns.color_palette("hls", self.n_employment)  # hls, husl, cubehelix
            
        if start_from is None:
            ax.set_xlim(self.min_age,max_age)
        else:
            ax.set_xlim(start_from,end_at)

        if title is not None:
            ax.set_title(title)

        if ymaxlim is not None or yminlim is not None:
            ax.set_ylim(yminlim,ymaxlim)


        ax.plot(x,y1,label = label)
        if y2 is not None:
            ax.plot(x,y2,label = label2)
        if y3 is not None:
            ax.plot(x,y3,label = label3)
        if y4 is not None:
            ax.plot(x,y4,label = label4)

        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel(ylabel)
        if noshow:
            if show_legend:
                handles, labels = ax.get_legend_handles_labels()
                if reverse:
                    handles,labels = handles[::-1],labels[::-1]
                ax.legend(handles,labels,fontsize = 8)
            return
        if show_legend:
            if not reverse:
                lgd = ax.legend(bbox_to_anchor = (1.05, 1), loc = 2, borderaxespad = 0.)
            else:
                handles, labels = ax.get_legend_handles_labels()
                lgd = ax.legend(handles[::-1], labels[::-1], bbox_to_anchor = (1.05, 1), loc = 2, borderaxespad = 0.)
            
        #fig.tight_layout()
        if figname is not None:
            if show_legend:
                plt.savefig(figname,bbox_inches = 'tight',bbox_extra_artists = (lgd,), format = self.figformat)
            else:
                plt.savefig(figname,bbox_inches = 'tight', format = self.figformat)
        plt.show()

    def plot_groups(self,y1,y2 = None,y3 = None,y4 = None,label = '',ylabel = '',label2 = None,label3 = None,label4 = None,
            ylimit = None,show_legend = True,start_from = None,figname = None,
            yminlim = None,ymaxlim = None,grayscale = False,title = None,reverse = False,ax = None):
        '''
        Ryhmäkohtaiset sarjat (y1: n_time x 6) iän mukaan. Jos ax annetaan, piirretään siihen (legenda kuvan sisään, ei show/savefig).
        '''
        noshow = ax is not None
        if ax is None:
            fig,ax = plt.subplots()
        if start_from is None:
            x = np.linspace(self.min_age,self.max_age,self.n_time)
        else:
            x_n = self.max_age-start_from+1
            x_t = int(np.round((x_n-1)*self.inv_timestep))+1
            x = np.linspace(start_from,self.max_age,x_t)
            y1 = y1[self.map_age(start_from):,:]
            if y2 is not None:
                y2 = y2[self.map_age(start_from):,:]
            if y3 is not None:
                y3 = y3[self.map_age(start_from):,:]
            if y4 is not None:
                y4 = y4[self.map_age(start_from):,:]

        if grayscale:
            pal = sns.light_palette("black", 8, reverse = True)
        else:
            pal = sns.color_palette("hls", self.n_employment)  # hls, husl, cubehelix
            
        if start_from is None:
            ax.set_xlim(self.min_age,self.max_age)
        else:
            ax.set_xlim(start_from,self.max_age)

        if title is not None:
            ax.set_title(title)

        if ymaxlim is not None or yminlim is not None:
            ax.set_ylim(yminlim,ymaxlim)


        for g in range(6):
            ax.plot(x,y1[:,g],label = 'group '+str(g))
        if y2 is not None:
            ax.plot(x,y2,label = label2)
        if y3 is not None:
            ax.plot(x,y3,label = label3)
        if y4 is not None:
            ax.plot(x,y4,label = label4)

        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel(ylabel)
        if noshow:
            if show_legend:
                ax.legend(fontsize = 8)
            return
        if show_legend:
            if not reverse:
                lgd = ax.legend(bbox_to_anchor = (1.05, 1), loc = 2, borderaxespad = 0.)
            else:
                handles, labels = ax.get_legend_handles_labels()
                lgd = ax.legend(handles[::-1], labels[::-1], bbox_to_anchor = (1.05, 1), loc = 2, borderaxespad = 0.)
            
        #fig.tight_layout()
        if figname is not None:
            if show_legend:
                plt.savefig(figname,bbox_inches = 'tight',bbox_extra_artists = (lgd,), format = self.figformat)
            else:
                plt.savefig(figname,bbox_inches = 'tight', format = self.figformat)
        plt.show()

    def plot_states(self,statistic,ylabel = '',ylimit = None,show_legend = True,parent = False,unemp = False,no_ve = False,
                    start_from = None,end_at = None,stack = True,figname = None,yminlim = None,ymaxlim = None,work60 = False,
                    onlyunemp = False,reverse = False,grayscale = False,emp = False,oa_emp = False,oa_unemp = False,
                    all_emp = False,sv = False,normalize = False,add_student = True,ax = None,legend_infig = False,
                    plot_workforce = False):
        if start_from is None:
            x = np.linspace(self.min_age,self.max_age,self.n_time)
            x = x[:statistic.shape[0]]
        else:
            x_n = self.max_age-start_from+1
            x_t = int(np.round((x_n-1)*self.inv_timestep))+1
            x = np.linspace(start_from,self.max_age,x_t)
            statistic = statistic[self.map_age(start_from):]
            x = x[:statistic.shape[0]]

        ura_emp = statistic[:,1]
        ura_ret = statistic[:,2]
        ura_unemp = statistic[:,0]
        if self.version in self.complex_models:
            ura_disab = statistic[:,3]
            ura_pipe = statistic[:,4]
            ura_mother = statistic[:,5]
            mlnw = getattr(self.episodestats,'motherleave_nonwork_state',None)
            ura_mother_nw = statistic[:,mlnw] if mlnw is not None and statistic.shape[1]>mlnw else None # äitiysvapaa ilman työsuhdetta
            ura_dad = statistic[:,6]
            flnw = getattr(self.episodestats,'fatherleave_nonwork_state',None)
            ura_dad_nw = statistic[:,flnw].copy() if flnw is not None and statistic.shape[1]>flnw else 0*ura_dad # isyysvapaa ilman työsuhdetta
            ura_kht = statistic[:,7]
            ura_vetyo = statistic[:,9]
            ura_veosatyo = statistic[:,8]
            ura_osatyo = statistic[:,10]
            ura_outsider = statistic[:,11]
            if add_student and getattr(self.episodestats,'working_student_state',16) is not None:
                ura_student = statistic[:,12]+statistic[:,16]
            else:
                ura_student = statistic[:,12]
            ura_tyomarkkinatuki = statistic[:,13]
            ura_svpaiva = np.sum(statistic[:,[k for k in getattr(self.episodestats,'sickleave_states',[14]) if k<statistic.shape[1]]],axis=1) # 14 (+17 v12)
            ura_sv_tyosuhde = statistic[:,14].copy() # työvoimaan vain työsuhteesta sairauspäivärahalla olevat (14), ei 17
        else:
            ura_osatyo = 0 #statistic[:,3]

        if normalize:
            ymaxlim = 1.00
            scale = np.sum(statistic,1)
            ura_emp /= scale
            ura_ret /= scale
            ura_unemp /= scale
            if self.version in self.complex_models:
                ura_disab /= scale
                ura_pipe /= scale
                ura_mother /= scale
                if ura_mother_nw is not None:
                    ura_mother_nw /= scale
                ura_dad /= scale
                ura_dad_nw /= scale
                ura_kht /= scale
                ura_vetyo /= scale
                ura_veosatyo /= scale
                ura_osatyo /= scale
                ura_outsider /= scale
                ura_student /= scale
                ura_tyomarkkinatuki /= scale
                ura_svpaiva /= scale
                ura_sv_tyosuhde /= scale
            else:
                ura_osatyo = 0 #statistic[:,3]

        # työvoima: työlliset (ml. äitiysvapaa työsuhteesta 5, isyysvapaa 6 ja sairauspäiväraha työsuhteesta 14) ja työttömät;
        # äitiysvapaa (16) ja sairauspäiväraha (17) ilman työsuhdetta eivät kuulu työvoimaan (vrt. episodestats.comp_workforce)
        # isyysvapaa ilman työsuhdetta (19) ei kuulu työvoimaan; kuvissa isyysvapaa on kaikki isyysvapaalla olevat (ura_dad_all)
        ura_tyovoima = ura_sv_tyosuhde+ura_osatyo+ura_mother+ura_dad+ura_vetyo+ura_emp+ura_veosatyo+ura_pipe+ura_tyomarkkinatuki+ura_unemp
        if self.version in self.complex_models:
            ura_dad_all = ura_dad+ura_dad_nw

        if no_ve:
            ura_ret[-2:-1] = None

        if ax is None:
            fig,ax = plt.subplots()
            noshow = False
        else:
            noshow = True
            #fig,ax = plt.subplots()

        if stack:
            if grayscale:
                pal = sns.light_palette("black", 8, reverse = True)
            else:
                pal = sns.color_palette("colorblind", self.n_employment)  # hls, husl, cubehelix
            reverse = True

            if parent:
                if self.version in self.complex_models:
                    if ura_mother_nw is not None:
                        ax.stackplot(x,ura_mother,ura_mother_nw,ura_dad_all,ura_kht,
                            labels = (self.labels['äitiysvapaa'],self.labels['äitiysvapaa ei työsuhdetta'],self.labels['isyysvapaa'],self.labels['khtuki']), colors = pal)
                    else:
                        ax.stackplot(x,ura_mother,ura_dad_all,ura_kht,
                            labels = (self.labels['äitiysvapaa'],self.labels['isyysvapaa'],self.labels['khtuki']), colors = pal)
            elif unemp:
                if self.version in self.complex_models:
                    ax.stackplot(x,ura_unemp,ura_pipe,ura_student,ura_outsider,ura_tyomarkkinatuki,ura_svpaiva,
                        labels = (self.labels['tyött'],self.labels['putki'],self.labels['opiskelija'],self.labels['ulkona'],self.labels['tm-tuki'],self.labels['svpaivaraha']), colors = pal)
                else:
                    ax.stackplot(x,ura_unemp,labels = (self.labels['tyött']), colors = pal)
            elif onlyunemp:
                if self.version in self.complex_models:
                    #urasum = np.nansum(statistic[:,[0,4,11,13]],axis = 1)/100
                    urasum = np.nansum(statistic[:,[0,4,13]],axis = 1)/100
                    osuus = (1.0-np.array([0.84,0.68,0.62,0.58,0.57,0.55,0.53,0.50,0.29]))*100
                    xx = np.array([22.5,27.5,32.5,37.5,42.5,47.5,52.5,57.5,62.5])
                    ax.stackplot(x,ura_unemp/urasum,ura_pipe/urasum,ura_tyomarkkinatuki/urasum,
                        labels = (self.labels['ansiosidonnainen'],self.labels['lisäpäivät'],self.labels['tm-tuki']), colors = pal)
                    ax.plot(xx,osuus,color = 'k')
                else:
                    ax.stackplot(x,ura_unemp,labels = (self.labels['tyött']), colors = pal)
            else:
                if self.version in self.complex_models:
                    sarjat = [ura_emp,ura_osatyo,ura_vetyo,ura_veosatyo,ura_unemp,ura_tyomarkkinatuki,ura_pipe,ura_svpaiva,ura_mother,ura_dad_all,ura_ret,ura_disab,ura_kht,ura_student,ura_outsider]
                    nimet = [self.labels['työssä'],self.labels['osatyö'],self.labels['ve+työ'],self.labels['ve+osatyö'],
                                  self.labels['työtön'],self.labels['tm-tuki'],self.labels['työttömyysputki'],self.labels['svpaivaraha'],
                                  self.labels['äitiysvapaa'],self.labels['isyysvapaa'],
                                  self.labels['vanhuuseläke'],self.labels['tk-eläke'],
                                  self.labels['khtuki'],self.labels['student'],self.labels['outsider']]
                    if ura_mother_nw is not None: # äitiysvapaa ilman työsuhdetta äitiysvapaan perään
                        sarjat.insert(9,ura_mother_nw)
                        nimet.insert(9,self.labels['äitiysvapaa ei työsuhdetta'])
                    ax.stackplot(x,*sarjat,labels = tuple(nimet),colors = pal)
                else:
                    ax.stackplot(x,ura_emp,ura_unemp,ura_ret,
                        labels = (self.labels['työssä'],self.labels['työtön'],self.labels['vanhuuseläke']), colors = pal)

            if plot_workforce:
                ax.plot(x,ura_tyovoima,linewidth = 1.5,color='black')
                workforce = 100*self.empstats.workforce_stats(g = 0)
                #workforce = 100*self.episodestats.comp_workforce(self.episodestats.empstate,self.episodestats.alive,ratio = True)
                ax.plot(x,workforce,'--',linewidth = 1.5,color='green')

            if ymaxlim is None:
                ax.set_ylim(0, 100)
            else:
                ax.set_ylim(yminlim,ymaxlim)
        else:
            if parent:
                if self.version in self.complex_models:
                    ax.plot(x,ura_mother,label = self.labels['äitiysvapaa'])
                    if ura_mother_nw is not None:
                        ax.plot(x,ura_mother_nw,label = self.labels['äitiysvapaa ei työsuhdetta'])
                    ax.plot(x,ura_dad_all,label = self.labels['isyysvapaa'])
                    ax.plot(x,ura_kht,label = self.labels['khtuki'])
            elif unemp:
                ax.plot(x,ura_unemp,label = self.labels['tyött'])
                if self.version in self.complex_models:
                    ax.plot(x,ura_tyomarkkinatuki,label = self.labels['tm-tuki'])
                    ax.plot(x,ura_student,label = self.labels['student'])
                    ax.plot(x,ura_outsider,label = self.labels['outsider'])
                    ax.plot(x,ura_pipe,label = self.labels['putki'])
            elif oa_unemp:
                ax.plot(x,ura_unemp,label = self.labels['tyött'])
                if self.version in self.complex_models:
                    ax.plot(x,ura_tyomarkkinatuki,label = self.labels['tm-tuki'])
                    ax.plot(x,ura_student,label = self.labels['student'])
                    ax.plot(x,ura_outsider,label = self.labels['outsider'])
                    ax.plot(x,ura_pipe,label = self.labels['putki'])
                    ax.plot(x,ura_osatyo,label = self.labels['osa-aika'])
            elif emp:
                ax.plot(x,ura_emp,label = self.labels['kokoaikatyö'])
                ax.plot(x,ura_osatyo,label = self.labels['osatyö'])
            elif oa_emp:
                ax.plot(x,ura_veosatyo,label = self.labels['ve+kokoaikatyö'])
                ax.plot(x,ura_vetyo,label = self.labels['ve+osatyö'])
            elif all_emp:
                ax.plot(x,ura_emp,label = self.labels['kokoaikatyö'])
                ax.plot(x,ura_osatyo,label = self.labels['osatyö'])
                ax.plot(x,ura_veosatyo,label = self.labels['ve+osatyö'])
                ax.plot(x,ura_vetyo,label = self.labels['ve+työ'])
            elif sv:
                ax.plot(x,ura_svpaiva,label = self.labels['sv-päiväraha'])
            elif work60:
                ax.plot(x,ura_ret,label = self.labels['eläke'])
                ax.plot(x,ura_emp,label = self.labels['kokoaikatyö'])
                if self.version in self.complex_models:
                    ax.plot(x,ura_osatyo,label = self.labels['osatyö'])
                    ax.plot(x,ura_vetyo,label = self.labels['ve+kokoaikatyö'])
                    ax.plot(x,ura_veosatyo,label = self.labels['ve+osatyö'])
            else:
                ax.plot(x,ura_unemp,label = self.labels['tyött'])
                ax.plot(x,ura_ret,label = self.labels['eläke'])
                ax.plot(x,ura_emp,label = self.labels['kokoaikatyö'])
                if self.version in self.complex_models:
                    ax.plot(x,ura_osatyo,label = self.labels['osatyö'])
                    ax.plot(x,ura_disab,label = self.labels['tk'])
                    ax.plot(x,ura_pipe,label = self.labels['putki'])
                    ax.plot(x,ura_tyomarkkinatuki,label = self.labels['tm-tuki'])
                    ax.plot(x,ura_mother,label = self.labels['äitiysvapaa'])
                    if ura_mother_nw is not None:
                        ax.plot(x,ura_mother_nw,label = self.labels['äitiysvapaa ei työsuhdetta'])
                    ax.plot(x,ura_dad_all,label = self.labels['isyysvapaa'])
                    ax.plot(x,ura_kht,label = self.labels['khtuki'])
                    ax.plot(x,ura_vetyo,label = self.labels['ve+kokoaikatyö'])
                    ax.plot(x,ura_veosatyo,label = self.labels['ve+osatyö'])
                    ax.plot(x,ura_student,label = self.labels['student'])
                    ax.plot(x,ura_outsider,label = self.labels['outsider'])
                    ax.plot(x,ura_svpaiva,label = self.labels['svpaivaraha'])
            if plot_workforce:
                ax.plot(x,ura_tyovoima,linewidth = 1.5,color='black')
                ax.plot(x,ura_tyovoima,linewidth = 1.5,color='black')

        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel(ylabel)
        if show_legend:
            if legend_infig:
                lgd = ax.legend(bbox_to_anchor = (0.10, 0.5), loc = 2, borderaxespad = 0.)
            else:
                if not reverse:
                    lgd = ax.legend(bbox_to_anchor = (1.05, 1), loc = 2, borderaxespad = 0.)
                else:
                    handles, labels = ax.get_legend_handles_labels()
                    lgd = ax.legend(handles[::-1], labels[::-1], bbox_to_anchor = (1.05, 1), loc = 2, borderaxespad = 0.)

        if start_from is None:
            if end_at is None:
                ax.set_xlim(self.min_age,self.max_age)
            else:
                ax.set_xlim(self.min_age,end_at)
        else:
            if end_at is None:
                ax.set_xlim(start_from,self.max_age)
            else:
                ax.set_xlim(start_from,end_at)
                
        if ylimit is not None:
            ax.set_ylim([0,ylimit])
        #fig.tight_layout()
        if not noshow:
            if figname is not None:
                if show_legend:
                    plt.savefig(figname,bbox_inches = 'tight',bbox_extra_artists = (lgd,), format = self.figformat)
                else:
                    plt.savefig(figname,bbox_inches = 'tight', format = self.figformat)
            plt.show()

    def plot_toe(self):
        if self.version in self.complex_models:
            self.plot_ratiostates(self.episodestats.stat_toe,'työssäolo-ehdon pituus 28 kk aikana [v]',stack = False)

    def plot_sal_pair(self):
        '''Keskipalkka tiloittain | työlliset kahden paneelin kuviona.'''
        self.plot_pair(lambda ax: self.plot_states(self.episodestats.salaries_emp,'Keskipalkka [e/v]',stack = False,ax = ax),
                       lambda ax: self.plot_states(self.episodestats.salaries_emp,'Keskipalkka [e/v]',stack = False,emp = True,ax = ax),
                       titles = ('Keskipalkka tiloittain','Keskipalkka, työlliset'))

    def plot_sal(self):
        '''Keskipalkka: tiloittain | työlliset (pari) sekä kaikki työlliset.'''
        self.plot_sal_pair()
        self.plot_states(self.episodestats.salaries_emp,'Keskipalkka [e/v]',stack = False,all_emp = True)

    def plot_moved_to(self,state,name=None):
        '''Siirtyneet tilaan (ja tilasta) kahden paneelin kuviona, ks. plot_moved_state.'''
        self.plot_moved_state(state,name)

    def plot_moved_from(self,state,name=None):
        '''Siirtyneet tilasta (ja tilaan) kahden paneelin kuviona, ks. plot_moved_state.'''
        self.plot_moved_state(state,name)

    def plot_moved_state(self,state,name=None,figname=None):
        '''
        Siirtymät tilaan ja tilasta rinnakkain: vasemmalla tilaan siirtyneet lähtötiloittain,
        oikealla tilasta siirtyneet kohdetiloittain. Ensimmäinen kuvio % elossa olevista,
        toinen normalisoituna (osuus siirtymistä).
        '''
        if name is None:
            name = 'tila '+str(state)
        alive = self.episodestats.alive
        to_ratio = self.episodestats.siirtyneet_det[:,:,state]/alive*100
        from_ratio = self.episodestats.siirtyneet_det[:,state,:]/alive*100
        ymax = min(100,1.1*np.nanmax([np.nanmax(np.cumsum(to_ratio,1)),np.nanmax(np.cumsum(from_ratio,1))]))
        if not np.isfinite(ymax) or ymax <= 0:
            ymax = 1
        for normalize in (False,True):
            fig,axs = plt.subplots(1,2,figsize = (14,5),sharey = True)
            ylim = 1 if normalize else ymax
            yl = 'Osuus siirtymistä' if normalize else 'Siirtyneet, % elossa olevista'
            self.plot_states(to_ratio,ylabel = yl,stack = True,yminlim = 0,ymaxlim = ylim,normalize = normalize,
                             ax = axs[0],show_legend = False)
            self.plot_states(from_ratio,ylabel = yl,stack = True,yminlim = 0,ymaxlim = ylim,normalize = normalize,
                             ax = axs[1],show_legend = True)
            axs[0].set_title(f'Siirtyneet tilaan: {name}')
            axs[1].set_title(f'Siirtyneet tilasta: {name}')
            axs[1].set_ylabel('')
            axs[1].tick_params(labelleft = True)
            plt.tight_layout()
            if figname is not None:
                plt.savefig(figname+('_norm' if normalize else '')+'.'+self.figformat,bbox_inches = 'tight',format = self.figformat)
            plt.show()

    def plot_moved(self):
        siirtyneet_ratio = self.episodestats.siirtyneet/self.episodestats.alive*100
        pysyneet_ratio = self.episodestats.pysyneet/self.episodestats.alive*100
        # pari: tilasta siirtyneet | tilassa pysyneet (lähtötiloittain, % elossa olevista)
        self.plot_pair(lambda ax: self.plot_states(siirtyneet_ratio,ylabel = 'Siirtyneet tilasta',stack = True,show_legend = False,ax = ax,
                            yminlim = 0,ymaxlim = min(100,1.1*np.nanmax(np.cumsum(siirtyneet_ratio,1)))),
                       lambda ax: self.plot_states(pysyneet_ratio,ylabel = 'Pysyneet tilassa',stack = True,ax = ax,
                            yminlim = 0,ymaxlim = min(100,1.1*np.nanmax(np.cumsum(pysyneet_ratio,1)))),
                       titles = ('Tilasta siirtyneet','Tilassa pysyneet'))
        tilat = [(1,'työssä (tila 1)'),(0,'työtön (tila 0)'),(13,'tm-tuki (tila 13)'),(10,'osa-aikatyö (tila 10)'),
                 (14,'sv-päiväraha, työsuhde (tila 14)')]
        if getattr(self.episodestats,'sickleave_nonwork_state',None) is not None:
            tilat.append((17,'sv-päiväraha, ei työsuhdetta (tila 17)'))
        tilat += [(11,'työvoiman ulkopuolella (tila 11)'),(2,'vanhuuseläke (tila 2)'),(5,'äitiysvapaa (tila 5)'),(7,'kotihoidontuki (tila 7)')]
        # muita: (12,'opiskelija'), (8,'ve+oatyö'), (9,'ve+työ'), (4,'putki')
        for state,name in tilat:
            self.plot_moved_state(state,name)

    def plot_ave_stay(self):
        '''
        Keskimääräiset kestot kahden paneelin kuvioina: kesto tiloittain | työuran pituus tiloittain (complex_models),
        kesto työssä | kesto työttömänä. Raportti kutsuu tätä plot_career-kutsun sijaan.
        '''
        tis = self.episodestats.time_in_state
        if self.version in self.complex_models:
            self.plot_pair(lambda ax: self.plot_states(tis,ylabel = 'Ka kesto tilassa',stack = False,show_legend = False,ax = ax),
                           lambda ax: self.plot_states(self.episodestats.stat_tyoura,ylabel = 'Työuran pituus [v]',stack = False,ax = ax),
                           titles = ('Keskimääräinen kesto tilassa','Työuran pituus tiloittain'))
        else:
            self.plot_states(tis,ylabel = 'Ka kesto tilassa',stack = False)
        self.plot_pair(lambda ax: self.plot_y(tis[:,1],ylabel = 'Ka kesto työssä',ax = ax),
                       lambda ax: self.plot_y(tis[:,0],ylabel = 'Ka kesto työttömänä',ax = ax),
                       titles = ('Keskimääräinen kesto työssä','Keskimääräinen kesto työttömänä'))

    def plot_ove(self):
        '''
        Osittaisen varhennetun vanhuuseläkkeen (ove) ottaneet kahden paneelin kuvioina:
        (1) osuus elossa olevista ryhmittäin ja yhteensä | osuus tilassa olevista tiloittain,
        (2) osuus työllisistä | osuus työttömistä.
        '''
        e = self.episodestats
        ove,emp = e.infostats_ove,e.empstate
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        with np.errstate(divide = 'ignore',invalid = 'ignore'):
            fig,axs = plt.subplots(1,2,figsize = (14,5))
            ovex = np.sum(e.infostats_ove_g*np.maximum(1,e.gempstate),axis = 1)/np.maximum(1,e.galive) # Suomessa elossa olevista
            self.plot_groups(ovex,start_from = 60,ylabel = 'Oven ottaneet, osuus',ax = axs[0],show_legend = False)
            axs[0].plot(x,np.sum(ove,axis = 1)/e.alive[:,0],'k-',lw = 2,label = 'kaikki')
            axs[0].set_xlim(60,70)
            axs[0].legend(fontsize = 8)
            axs[0].set_title('Oven ottaneet elossa olevista')
            self.plot_ratiostates(ove,ylabel = 'Ove',stack = False,start_from = 60,end_at = 70,add_student = False,ax = axs[1])
            axs[1].set_title('Oven ottaneet tilassa olevista')
            plt.tight_layout()
            plt.show()

            fig,axs = plt.subplots(1,2,figsize = (14,5),sharey = True)
            self.plot_y((ove[:,1]+ove[:,10])/(emp[:,1]+emp[:,10]),label = 'Kaikista työllisistä',
                y2 = ove[:,1]/emp[:,1],label2 = 'Kokotyöllisistä',
                y3 = ove[:,10]/emp[:,10],label3 = 'Osatyöllisistä',
                ylabel = 'Oven ottaneet',title = 'Työlliset',show_legend = True,start_from = 60,end_at = 70,ax = axs[0])
            self.plot_y((ove[:,0]+ove[:,13]+ove[:,4])/(emp[:,0]+emp[:,13]+emp[:,4]),label = 'Kaikista työttömistä',
                y2 = ove[:,0]/emp[:,0],label2 = 'Ansiosid.',
                y3 = ove[:,4]/emp[:,4],label3 = 'Putki',
                y4 = ove[:,13]/emp[:,13],label4 = 'TM-tuki',
                ylabel = 'Oven ottaneet',title = 'Työttömät',show_legend = True,start_from = 60,end_at = 70,ax = axs[1])
            axs[1].tick_params(labelleft = True)
            plt.tight_layout()
            plt.show()

    def plot_reward(self):
        '''
        Parin keskimääräinen hyöty (reward) tilassa olevaa kohden kahden paneelin kuvioina:
        kaikki tilat | ilman viimeistä ikää, työttömät ja osa-aikatyö | sama 60+, kaikki tilat 60+ | työ ja eläke 60+.
        '''
        rs = self.episodestats.rewstate
        yl = 'Parin keskireward tilassa olevaa kohden'
        def rp(ax,stat,show_legend = True,**kw):
            self.plot_ratiostates(stat,ylabel = yl,stack = False,show_legend = show_legend,ax = ax,**kw)
        self.plot_pair(lambda ax: rp(ax,rs,show_legend = False),
                       lambda ax: rp(ax,rs[:-1],no_ve = True),
                       titles = ('Kaikki tilat','Kaikki tilat ilman viimeistä ikää'))
        self.plot_pair(lambda ax: rp(ax,rs[:-1],show_legend = False,oa_unemp = True),
                       lambda ax: rp(ax,rs[:-1],oa_unemp = True,start_from = 60),
                       titles = ('Työttömät ja osa-aikatyö','Työttömät ja osa-aikatyö, 60+'))
        self.plot_pair(lambda ax: rp(ax,rs[:-1],show_legend = False,start_from = 60),
                       lambda ax: rp(ax,rs[:-1],start_from = 60,work60 = True),
                       titles = ('Kaikki tilat, 60+','Työ ja eläke, 60+'))
        #self.plot_y(np.sum(rs,axis = 1),label = 'Koko reward tilassa')

    def plot_prefnoise(self,figname = None):
        '''
        Työn mieluisuus (prefnoise) iän mukaan: keskiarvo tilaryhmittäin ja sukupuolittain.
        Positiivinen prefnoise = työ keskimääräistä mieluisampaa. Vaatii save_pop-simulaation (v12).
        '''
        pn = getattr(self.episodestats,'infostats_pop_prefnoise',None)
        if pn is None or not self.episodestats.save_pop:
            print('plot_prefnoise: prefnoise ei ole tallessa (vaatii save_pop ja v12-tilastot)')
            return

        emp = self.episodestats.popempstate
        alive = (emp != 15) & (emp != 18) # ei kuollut eikä ulkomailla
        pw = self.episodestats.get_pop_weights().astype(float)[:pn.shape[0]] # ryhmäpainot (aika,henkilö)
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        x = x[:pn.shape[0]]

        def masked_mean(mask):
            n = np.sum(mask,axis = 1)
            w = np.sum(mask*pw,axis = 1)
            s = np.sum(np.where(mask,pn,0.0)*pw,axis = 1)
            return np.where(n >= 20,s/np.where(w > 0,w,1.0),np.nan) # alle 20 havainnon pisteet pois

        groups = {'Työssä (koko- ja osa-aika)': [1,10],
                  'Työtön (ansio, putki, tmtuki)': [0,4,13],
                  'Vanhuuseläke (ml. työ)': [2,8,9],
                  'Työkyvyttömyyseläke': [3],
                  'Muut (vanhempainvapaa, opiskelu, työvoiman ulkop.)': [5,6,7,11,12,14]+([16,17] if self.episodestats.sickleave_nonwork_state is not None else [])+([19] if getattr(self.episodestats,'fatherleave_nonwork_state',None) is not None else [])}

        fig,axs = plt.subplots(1,2,figsize = (14,5))
        ax = axs[0]
        ax.plot(x,masked_mean(alive),'k-',lw = 2,label = 'Kaikki elossa olevat')
        for label,states in groups.items():
            ax.plot(x,masked_mean(np.isin(emp,states) & alive),label = label)
        ax.axhline(0,color = 'gray',lw = 0.5)
        ax.set_xlabel('Ikä')
        ax.set_ylabel('Prefnoise, keskiarvo')
        ax.set_title('Työn mieluisuus tilan mukaan')
        ax.legend(fontsize = 8)

        ax = axs[1]
        g = self.episodestats.infostats_group[:pn.shape[1],0]
        men = (g < 3)[None,:]
        women = (g >= 3)[None,:]
        work = np.isin(emp,[1,10])
        m_all = masked_mean(alive)
        sd = np.sqrt(np.sum(np.where(alive,(pn-np.nan_to_num(m_all)[:,None])**2,0.0)*pw,axis = 1)/np.maximum(np.sum(alive*pw,axis = 1),1e-9))
        sd = np.where(np.isnan(m_all),np.nan,sd)
        ax.fill_between(x,m_all-sd,m_all+sd,color = 'gray',alpha = 0.2,label = 'Kaikki ±1 sd')
        ax.plot(x,masked_mean(alive & men),'b-',label = 'Miehet')
        ax.plot(x,masked_mean(alive & women),'r-',label = 'Naiset')
        ax.plot(x,masked_mean(work & men),'b--',label = 'Miehet, työssä')
        ax.plot(x,masked_mean(work & women),'r--',label = 'Naiset, työssä')
        ax.axhline(0,color = 'gray',lw = 0.5)
        ax.set_xlabel('Ikä')
        ax.set_title('Työn mieluisuus sukupuolen mukaan')
        ax.legend(fontsize = 8)

        plt.tight_layout()
        if figname is not None:
            plt.savefig(figname+'_prefnoise.pdf', format = 'pdf')
        plt.show()

    def aitiysraha_minimi(self,year = None):
        '''
        Äitiysrahan vähimmäismäärä €/kk (25 päivää/kk), kuten fin_benefits.aitiysrahaXXXX.
        '''
        if year is None:
            year = getattr(self.episodestats,'year',2023)
        paiva = {2018: 27.86,2019: 27.86,2020: 28.94,2021: 29.05,2022: 29.67}
        if year in paiva:
            return paiva[year]*25
        return (27.86 if year < 2018 else 31.99)*25*(2023/1983 if year == 2028 else 1.0) # 2028: KEL-indeksin ennuste

    def plot_aitiysraha(self,figname = None,minimi = None,tol = 0.5):
        '''
        Äitiysrahojen suuruusjakauma (€/kk, henkilö-neljännekset, joilla raha > 0) ja vähimmäismääräisten osuus.
        Vähimmäismääräiseksi lasketaan raha, joka on enintään tol €/kk päässä vähimmäismäärästä.
        Vähimmäismäärää pienemmät rahat johtuvat samanaikaisesta palkasta (raha = max(minimi,...) - palkka).
        Vaatii save_pop-simulaation, jossa infostats_pop_aitiyspaivaraha on tallessa.
        '''
        self.plot_paivaraha_jakauma(getattr(self.episodestats,'infostats_pop_aitiyspaivaraha',None),
            self.aitiysraha_minimi() if minimi is None else minimi,
            nimi = 'Äitiysraha',monikko = 'Äitiysrahat',genetiivi = 'Äitiysrahojen',funktio = 'plot_aitiysraha',
            tilat = ((5,'työsuhteessa (5)'),(16,'ei työsuhdetta (16)')),
            ilman_rahaa = (5,'Äitiysvapaalla ilman rahaa (palkka maksetaan 1. neljänneksellä)'),
            xlim = (max(self.min_age,18),46),suffix = '_aitiysraha',figname = figname,tol = tol)

    def sairauspaivaraha_minimi(self,year = None):
        '''
        Sairauspäivärahan vähimmäismäärä €/kk (25 päivää/kk), kuten fin_benefits.sairauspaivarahaXXXX.
        '''
        if year is None:
            year = getattr(self.episodestats,'year',2023)
        paiva = {2018: 24.64,2019: 27.86,2020: 28.94,2021: 29.05,2022: 30.71}
        if year in paiva:
            return paiva[year]*25
        if year < 2018:
            return 24.64*25
        return 31.99*25*(2023/1983 if year == 2028 else 1.0) # 2028: KEL-indeksin ennuste

    def plot_svraha(self,figname = None,minimi = None,tol = 0.5):
        '''
        Sairauspäivärahojen suuruusjakauma (€/kk, henkilö-neljännekset, joilla raha > 0) ja vähimmäismääräisten osuus,
        vastaavasti kuin plot_aitiysraha. Tilat 14 (työsuhteesta) ja 17 (ilman työsuhdetta) eritellään.
        Vaatii save_pop-simulaation, jossa infostats_pop_sairauspaivaraha on tallessa.
        '''
        self.plot_paivaraha_jakauma(getattr(self.episodestats,'infostats_pop_sairauspaivaraha',None),
            self.sairauspaivaraha_minimi() if minimi is None else minimi,
            nimi = 'Sairauspäiväraha',monikko = 'Sairauspäivärahat',genetiivi = 'Sairauspäivärahojen',funktio = 'plot_svraha',
            tilat = ((14,'työsuhteesta (14)'),(17,'ei työsuhdetta (17)')),
            ilman_rahaa = (14,'Sairauspäivärahalla työsuhteesta ilman rahaa (palkka vähentää koko rahan)'),
            xlim = (max(self.min_age,18),self.max_age),suffix = '_svraha',figname = figname,tol = tol)

    def plot_paivaraha_jakauma(self,ar,minimi,nimi,monikko,genetiivi,funktio,tilat,ilman_rahaa,xlim,suffix,figname = None,tol = 0.5):
        '''
        Päivärahan (ar: n_time x n_pop, €/kk) suuruusjakauma ja vähimmäismääräisten osuus iän mukaan.
        tilat: ((tila,nimi),...) eriteltävät tilat; ilman_rahaa: (tila,teksti) tila, jossa rahattomien osuus raportoidaan.
        '''
        if ar is None or not self.episodestats.save_pop:
            print(f'{funktio}: rahoja ei ole tallessa henkilötasolla (vaatii save_pop ja uuden simulaation)')
            return

        recv = ar > 0
        if not np.any(recv):
            print(f'{funktio}: ei saajia')
            return
        v = ar[recv]
        pw = self.episodestats.get_pop_weights().astype(float)[:ar.shape[0],:ar.shape[1]] # ryhmäpainot (aika,henkilö)
        w = pw[recv]
        at_min = np.abs(ar-minimi) <= tol
        below = recv & (ar < minimi-tol)
        n_all = np.sum(w)
        share_min = np.sum(pw[at_min & recv])/n_all
        share_below = np.sum(pw[below])/n_all
        euro_min = np.sum(ar[at_min & recv]*pw[at_min & recv])/np.sum(v*w)
        ka = painotettu_keskiarvo(v,w)

        print(f'{monikko}: {len(v)} simuloitua henkilö-neljännestä, keskiarvo {ka:.0f} €/kk, mediaani {painotettu_mediaani(v,w):.0f} €/kk')
        print(f'Vähimmäismäärä {minimi:.2f} €/kk: {100*share_min:.1f} % saajista, {100*euro_min:.1f} % euroista')
        print(f'Alle vähimmäismäärän (palkka vähentää): {100*share_below:.1f} % saajista')
        pst = getattr(self.episodestats,'popempstate',None)
        if pst is not None:
            st = pst[:ar.shape[0],:ar.shape[1]]
            in0 = (st == ilman_rahaa[0])
            print(f'{ilman_rahaa[1]}: {100*np.sum(pw[in0 & ~recv])/max(1e-9,np.sum(pw[in0])):.1f} % neljänneksistä')
            for tila,tnimi in tilat:
                r = recv & (st == tila)
                if np.any(r):
                    print(f'  {tnimi}: {np.sum(r)} neljännestä, keskiarvo {painotettu_keskiarvo(ar[r],pw[r]):.0f} €/kk, vähimmäismääräisiä {100*painotettu_keskiarvo(np.abs(ar[r]-minimi) <= tol,pw[r]):.1f} %')

        fig,axs = plt.subplots(1,2,figsize = (14,5))
        ax = axs[0]
        top = np.percentile(v,99.5)
        bins = np.arange(0,top+50,50)
        ax.hist(v[v > minimi+tol],bins = bins,weights = w[v > minimi+tol],color = 'tab:blue',alpha = 0.8,label = 'Ansiosidonnainen')
        ax.hist(v[np.abs(v-minimi) <= tol],bins = bins,weights = w[np.abs(v-minimi) <= tol],color = 'tab:red',alpha = 0.9,
                label = f'Vähimmäismäärä ({100*share_min:.1f} % saajista)')
        if np.any(v < minimi-tol):
            ax.hist(v[v < minimi-tol],bins = bins,weights = w[v < minimi-tol],color = 'tab:gray',alpha = 0.8,
                    label = f'Alle vähimmäismäärän ({100*share_below:.1f} %)')
        ax.axvline(minimi,color = 'k',ls = '--',lw = 1)
        ax.set_xlabel(f'{nimi}, €/kk')
        ax.set_ylabel('Henkilö-neljänneksiä')
        ax.set_title(f'{genetiivi} jakauma (ka {ka:.0f} €/kk)')
        ax.legend(fontsize = 8)

        ax = axs[1]
        x = np.linspace(self.min_age,self.max_age,self.n_time)[:ar.shape[0]]
        ok = np.sum(recv,axis = 1) >= 20 # alle 20 havainnon pisteet pois
        n_t = np.where(ok,np.sum(recv*pw,axis = 1),1.0)
        sh_min = np.where(ok,np.sum((at_min & recv)*pw,axis = 1)/n_t,np.nan)
        sh_below = np.where(ok,np.sum(below*pw,axis = 1)/n_t,np.nan)
        mean_t = np.where(ok,np.sum(ar*recv*pw,axis = 1)/n_t,np.nan)
        ax.plot(x,100*sh_min,'r-',label = 'Vähimmäismääräisiä, % saajista')
        if np.any(below):
            ax.plot(x,100*sh_below,color = 'gray',label = 'Alle vähimmäismäärän, % saajista')
        ax.set_xlabel('Ikä')
        ax.set_ylabel('Osuus saajista, %')
        ax.set_ylim(0,100)
        ax2 = ax.twinx()
        ax2.plot(x,mean_t,'b--',label = 'Keskimääräinen raha, €/kk')
        ax2.set_ylabel('€/kk')
        ax2.set_ylim(bottom = 0)
        h1,l1 = ax.get_legend_handles_labels()
        h2,l2 = ax2.get_legend_handles_labels()
        ax.legend(h1+h2,l1+l2,fontsize = 8)
        ax.set_xlim(*xlim)
        ax.set_title(f'Vähimmäismääräiset iän mukaan ({100*euro_min:.1f} % euroista)')

        plt.tight_layout()
        if figname is not None:
            plt.savefig(figname+suffix+'.pdf', format = 'pdf')
        plt.show()

    def vector_to_array(self,x):
        return x[:,None]

    def plot_wage_reduction_compare(self,cc2,label1 = 'HO',label2 = 'baseline'):
        emp = np.array([1,10])
        unemp = np.array([0,13,4])
        gen_red = np.sum(self.episodestats.stat_wage_reduction*self.episodestats.empstate,axis = 1)[:,None]/np.maximum(1,self.episodestats.alive)
        gen_red2 = np.sum(cc2.episodestats.stat_wage_reduction*cc2.episodestats.empstate,axis = 1)[:,None]/np.maximum(1,cc2.episodestats.alive)
        print('average wage reduction',np.mean(self.episodestats.stat_wage_reduction),np.mean(cc2.episodestats.stat_wage_reduction))
        print(label1,label2)
        self.plot_y(gen_red,y2 = gen_red2,ylabel = 'Average wage reduction',label = label1,label2 = label2,show_legend = True)
        #for k in range(self.episodestats.stat_wage_reduction.shape[1]):
        #    print(f'state {k}',np.mean(self.episodestats.stat_wage_reduction[:,k]),np.mean(cc2.episodestats.stat_wage_reduction[:,k]))
        print('Ages 30-60')
        n_yhteiset = min(self.episodestats.stat_wage_reduction.shape[1],cc2.episodestats.stat_wage_reduction.shape[1]) # tilamäärät voivat erota
        for k in range(n_yhteiset):
            wr1 = np.mean(self.episodestats.stat_wage_reduction[self.map_age(30):self.map_age(60),k])
            wr2 = np.mean(cc2.episodestats.stat_wage_reduction[self.map_age(30):self.map_age(60),k])
            print(f'state {k}',wr1,wr2,wr1-wr2)

        for k in range(n_yhteiset):
            gen_red = self.episodestats.stat_wage_reduction[:,k]#/self.episodestats.empstate[:,k]
            gen_red2 = cc2.episodestats.stat_wage_reduction[:,k]#/cc2.episodestats.empstate[:,k]
            self.plot_y(gen_red,y2 = gen_red2,ylabel = f'Average wage reduction state {k}',label = label1,label2 = label2,show_legend = True)

    def plot_pair(self,left,right,titles = ('',''),sharey = False,figname = None):
        '''
        Kahden paneelin kuvio: left ja right ovat funktioita f(ax), jotka piirtävät paneeliin.
        Legenda oikeanpuoleisen paneelin ulkopuolelle (plot_states) tai paneelin sisään (plot_y).
        '''
        fig,axs = plt.subplots(1,2,figsize = (14,5),sharey = sharey)
        left(axs[0])
        right(axs[1])
        for ax,t in zip(axs,titles):
            if t:
                ax.set_title(t)
        if sharey:
            axs[1].tick_params(labelleft = True)
        plt.tight_layout()
        if figname is not None:
            plt.savefig(figname+'.'+self.figformat,format = self.figformat,bbox_inches = 'tight')
        plt.show()

    def plot_wage_reduction(self):
        '''
        Palkan reduktio (wage reduction) kahden paneelin kuvioina: keskiarvo | tiloittain, työttömät | työlliset,
        ja tiloittain, työttömät ja työlliset miehet | naiset.
        '''
        e = self.episodestats
        wr,wr_g = e.stat_wage_reduction,e.stat_wage_reduction_g
        gen_red = np.sum(wr*e.empstate,axis = 1)[:,None]/np.maximum(1,e.alive)
        print(np.mean(wr),np.sum(wr*e.empstate),np.sum(e.alive))
        #for k in range(wr.shape[1]):
        #    print(k,np.mean(wr[:,k]))
        #for k in range(wr.shape[1]):
        #    print(k,np.mean(wr[self.map_age(30):self.map_age(60),k]))
        gen_red_m = np.sum(np.sum(wr_g[:,:,0:3]*e.gempstate[:,:,0:3],axis = 2),axis = 1)[:,None]/np.maximum(1,np.sum(e.galive[:,0:3],axis = 1))[:,None]
        gen_red_w = np.sum(np.sum(wr_g[:,:,3:6]*e.gempstate[:,:,3:6],axis = 2),axis = 1)[:,None]/np.maximum(1,np.sum(e.galive[:,3:6],axis = 1))[:,None]
        def tilaka(g0):
            '''Sukupuolen keskiarvo tiloittain: ryhmien keskiarvot painotettuina tilassa olevien määrällä.'''
            n = e.gempstate[:,:,g0:g0+3]
            n_s = np.sum(n,axis = 2)
            return np.sum(wr_g[:,:,g0:g0+3]*n,axis = 2)/np.where(n_s > 0,n_s,1.0)
        wr_m,wr_w = tilaka(0),tilaka(3)
        yl = 'wage-reduction tilassa'

        self.plot_pair(lambda ax: self.plot_y(gen_red,label = 'kaikki',y2 = gen_red_w,label2 = 'naiset',y3 = gen_red_m,label3 = 'miehet',
                                              ylabel = 'Average wage reduction',show_legend = True,ax = ax),
                       lambda ax: self.plot_states(wr,ylabel = yl,stack = False,ax = ax),
                       titles = ('Keskimääräinen palkan reduktio','Tiloittain'))
        self.plot_pair(lambda ax: self.plot_states(wr,ylabel = yl,stack = False,unemp = True,ax = ax),
                       lambda ax: self.plot_states(wr,ylabel = yl,stack = False,emp = True,ax = ax),
                       titles = ('Työttömät','Työlliset'))
        for kw,nimi in (({},'tiloittain'),({'unemp': True},'työttömät'),({'emp': True},'työlliset')):
            self.plot_pair(lambda ax,kw = kw: self.plot_states(wr_m,ylabel = yl,stack = False,show_legend = False,ax = ax,**kw),
                           lambda ax,kw = kw: self.plot_states(wr_w,ylabel = yl,stack = False,ax = ax,**kw),
                           titles = (f'Miehet, {nimi}',f'Naiset, {nimi}'),sharey = True)
        self.plot_wage_reduction_working()

    # koulutusryhmät sukupuolen sisällä (rates.group_weights): 0 perus/toinen aste, 1 ISCED 4-6, 2 ISCED 7-8
    WR_RYHMAT = ('perus/toinen aste','ISCED 4-6','ISCED 7-8')

    def plot_wage_reduction_working(self,smooth: int = 5,min_n: float = 20,figname = None):
        '''
        Palkan reduktio työssä olevilla koulutusryhmittäin, 2x2: rivit kokoaikatyö (tila 1) | osa-aikatyö (tila 10),
        sarakkeet miehet | naiset. Musta katkoviiva on sukupuolen keskiarvo (painotettu tilassa olevien määrällä).
        smooth: liukuvan keskiarvon ikkuna (neljännesvuosia), painotettu tilassa olevien määrällä; min_n: ikkunan
        henkilömäärä, jota pienemmät kohdat jätetään piirtämättä (osa-aikatyössä ryhmät ovat pieniä).
        '''
        e = self.episodestats
        wr,ge = e.stat_wage_reduction_g,e.gempstate
        x = self.min_age+np.arange(wr.shape[0])*self.timestep
        ikkuna = np.ones(max(1,int(smooth)))

        def tasoita(y,n):
            '''Henkilömäärällä painotettu liukuva keskiarvo; NaN, jos ikkunassa alle min_n henkilöä.'''
            sn = np.convolve(n,ikkuna,mode = 'same')
            with np.errstate(divide = 'ignore',invalid = 'ignore'):
                ka = np.convolve(y*n,ikkuna,mode = 'same')/sn
            return np.where(sn >= min_n,100*ka,np.nan)

        fig,axs = plt.subplots(2,2,figsize = (14,9),sharex = True,sharey = 'row')
        for r,(tila,tilanimi) in enumerate(((1,'kokoaikatyö'),(10,'osa-aikatyö'))):
            for c,(sukup,g0) in enumerate(((self.labels['Miehet'],0),(self.labels['Naiset'],3))):
                ax = axs[r,c]
                gs = range(g0,g0+3)
                for k,g in enumerate(gs):
                    ax.plot(x,tasoita(wr[:,tila,g],ge[:,tila,g]),label = f'ryhmä {k} ({self.WR_RYHMAT[k]})')
                n_s = np.sum(ge[:,tila,g0:g0+3],axis = 1)
                with np.errstate(divide = 'ignore',invalid = 'ignore'):
                    wr_s = np.nan_to_num(np.sum(wr[:,tila,g0:g0+3]*ge[:,tila,g0:g0+3],axis = 1)/n_s)
                ax.plot(x,tasoita(wr_s,n_s),'k--',label = f'{sukup} yhteensä')
                ax.axhline(0,color = 'gray',lw = 0.5)
                ax.set_title(f'{sukup}, {tilanimi}')
                ax.set_ylabel('palkan reduktio, %')
                if r == 1:
                    ax.set_xlabel(self.labels['age'])
                ax.legend(fontsize = 8)
                ax.tick_params(labelleft = True)
        plt.tight_layout()
        if figname is not None:
            plt.savefig(figname+'.'+self.figformat,format = self.figformat,bbox_inches = 'tight')
        plt.show()

    def plot_unemp_durations(self,figname = None):
        '''
        Työttömyyden kesto: otsikko, selitys ja plot_distrib-kuviot kolmelle työttömyysjakson määritelmälle.
        Vaatii save_pop-datan (popempstate).
        '''
        print_html('<h2>Työttömyyden kesto</h2>')
        print_html(
            '<p>Kuviot kuvaavat mallin työttömyysjaksojen kestoja. Jakso alkaa, kun henkilö siirtyy johonkin '
            'tarkasteltavista työttömyystiloista, ja päättyy, kun hän siirtyy tilaan, joka ei kuulu niihin. '
            'Siirtymä työttömyystilasta toiseen (esim. ansiosidonnaiselta lisäpäiville tai työmarkkinatuelle) '
            'jatkaa samaa jaksoa. Mukana ovat vain päättyneet jaksot. Vaaka-akselilla on jakson kesto vuosina, '
            'ja pystyviivat merkitsevät ansiopäivärahan enimmäiskestoja 300, 400 ja 500 päivää.</p>'
            '<p>Jokaisesta määritelmästä piirretään kaksi kahden paneelin kuviota:</p><ol>'
            '<li>Vasemmalla <b>kestojakauma</b>: päättyneiden jaksojen pituuksien jakauma (todennäköisyys, logaritminen asteikko). '
            'Oikealla <b>työllistymisen hasardi</b>: niistä, joiden jakso on kestänyt vähintään x vuotta, se osuus, joka '
            'työllistyy (kokoaika- tai osa-aikatyöhön, tilat 1 ja 10) seuraavan aika-askeleen (neljännesvuoden) aikana.</li>'
            '<li>Vasemmalla <b>poistumishasardi</b>: sama osuus kaikille siirtymille pois työttömyydestä '
            '(työ, työvoiman ulkopuolelle, eläke, kuolema jne.), vertailuna Kyyrän & Pesolan sekä Korpelan poistumisarviot. '
            'Oikealla työllistymisen hasardi verrattuna Kyyrän & Pesolan ja Korpelan empiirisiin arvioihin.</li>'
            '</ol>')

        print_html('<h3>Ansiosidonnainen, lisäpäivät ja työmarkkinatuki</h3>'
                   '<p>Työttömyystilat 0 (ansiosidonnainen), 4 (lisäpäivät) ja 13 (työmarkkinatuki). '
                   'Mukana jaksot, jotka ovat päättyneet ennen 50 vuoden ikää. Rajaus poistaa lisäpäivien '
                   '(oikeus vasta noin 60 vuoden iästä) ja vanhuuseläkkeelle siirtymisen vaikutuksen kestoihin.</p>')
        self.plot_distrib(label = 'Jakauma ansiosidonnainen+tmtuki+putki, jakso päättynyt ennen 50v ikää',ansiosid = True,tmtuki = True,putki = True,outsider = False,max_age = 50,figname = figname)

        if self.version in self.complex_models:
            print_html('<h3>Ansiosidonnainen ja lisäpäivät</h3>'
                       '<p>Työttömyystilat 0 ja 4 ilman työmarkkinatukea: siirtymä ansiosidonnaiselta '
                       'työmarkkinatuelle päättää jakson. Kuvaa ansiopäivärahan enimmäiskeston vaikutusta. '
                       'Mukana jaksot, jotka ovat päättyneet ennen 50 vuoden ikää.</p>')
            self.plot_distrib(label = 'Jakauma ansiosidonnainen+putki, jakso päättynyt ennen 50v ikää',plot_bu = False,ansiosid = True,tmtuki = False,putki = True,outsider = False,max_age = 50)

            print_html('<h3>Työmarkkinatuki</h3>'
                       '<p>Vain työmarkkinatuki (tila 13), kaikki iät. Jakso alkaa siirtymästä työmarkkinatuelle '
                       '(myös ansiosidonnaiselta) ja päättyy, kun henkilö siirtyy pois työmarkkinatuelta.</p>')
            self.plot_distrib(label = 'Jakauma tmtuki',ansiosid = False,tmtuki = True,putki = False,outsider = False)

            self.plot_tmtuki_kestot(figname = figname)
        # muita: ansiosid+tmtuki ilman putkea, työvoiman ulkopuoliset (outsider = True), laaja (laaja = True)

    def plot_tmtuki_kestot(self,rajat = (2,5,10),max_age = 65,figname = None):
        '''
        Yli rajat vuotta yhtäjaksoisesti työttömänä olleiden osuus työmarkkinatuen saajista iän mukaan;
        vasemmalla kaikki, oikealla eriteltynä sen mukaan, millä etuudella työttömyys alkoi.
        Vaatii save_pop-datan (popempstate).
        '''
        rajateksti = ', '.join(str(r) for r in rajat[:-1])+' ja '+str(rajat[-1]) if len(rajat)>1 else str(rajat[0])
        print_html('<h3>Pitkään työttömänä olleet työmarkkinatuella</h3>'
                   f'<p>Kuviot näyttävät iän mukaan, kuinka suuri osa työmarkkinatuen saajista on ollut työttömänä yli {rajateksti} vuotta.</p><ul>'
                   '<li><b>Vasemmalla</b> ovat kaikki työmarkkinatuen saajat.</li>'
                   '<li><b>Oikealla</b> saajat on jaettu kahteen ryhmään sen mukaan, alkoiko nykyinen työttömyys ansiosidonnaiselta '
                   '(yhtenäinen viiva) vai suoraan työmarkkinatuelta (katkoviiva). Osuudet on laskettu kummankin ryhmän omista '
                   'saajista, joten viivoja ei voi laskea yhteen. Ansiosidonnaiselta alkaneet tulevat työmarkkinatuelle yleensä '
                   'vasta enimmäisajan täytyttyä, joten heistä suurin osa on ollut työttömänä pitkään.</li></ul>'
                   '<p>Kesto on yhtäjaksoinen aika ansiosidonnaisella, lisäpäivillä ja työmarkkinatuella. Mukana ovat myös kesken olevat '
                   'jaksot. Työ tai muu tila katkaisee jakson. Sairauspäiväraha ilman työsuhdetta ei katkaise jaksoa eikä kerrytä kestoa. '
                   'Osuudet on painotettu ikä- ja ryhmäpainoin. Viiva puuttuu iästä, jossa on alle 30 havaintoa.</p>')
        iat,osuudet,osuudet_alku = self.episodestats.comp_tmtuki_kestot(rajat = rajat)
        m = iat<max_age
        fig,axs = plt.subplots(1,2,figsize = (14,5),sharey = True)
        for j,raja in enumerate(rajat):
            axs[0].plot(iat[m],100*osuudet[m,j],color = f'C{j}',label = f'yli {raja} vuotta työttömänä')
            axs[1].plot(iat[m],100*osuudet_alku[m,j,0],color = f'C{j}',ls = '-',label = f'yli {raja} v, alkoi ansiosidonnaiselta')
            axs[1].plot(iat[m],100*osuudet_alku[m,j,1],color = f'C{j}',ls = '--',label = f'yli {raja} v, alkoi työmarkkinatuelta')
        axs[0].set_title('Kaikki työmarkkinatuen saajat')
        axs[1].set_title('Työttömyyden alkuetuuden mukaan')
        for ax in axs:
            ax.set_xlabel(self.labels['age'])
            ax.set_ylim(0,100)
            ax.legend(loc = 'upper center',bbox_to_anchor = (0.5,-0.12),ncol = 3,frameon = False,fontsize = 9)
        axs[0].set_ylabel('osuus työmarkkinatuen saajista, %')
        axs[1].set_ylabel('osuus ryhmän työmarkkinatuen saajista, %')
        axs[1].tick_params(labelleft = True)
        plt.tight_layout()
        if figname is not None:
            plt.savefig(figname+'tmtuki_kestot.'+self.figformat, format = self.figformat,bbox_inches = 'tight')
        plt.show()

    def plot_distrib(self,label = '',plot_emp = False,plot_bu = False,ansiosid = False,tmtuki = False,putki = False,outsider = False,max_age = 500,laaja = False,max = 4,
                     figname = None,v2=False):
        
        if v2:
            unemp_distrib,emp_distrib,unemp_distrib_bu = self.episodestats.comp_empdistribs_v2(ansiosid = ansiosid,tmtuki = tmtuki,putki = putki,outsider = outsider,max_age = max_age,laaja = laaja)
            tyoll_distrib,tyoll_distrib_bu = self.episodestats.comp_tyollistymisdistribs_v2(ansiosid = ansiosid,tmtuki = tmtuki,putki = putki,outsider = outsider,max_age = max_age,laaja = laaja)
        else:
            unemp_distrib,emp_distrib,unemp_distrib_bu = self.episodestats.comp_empdistribs(ansiosid = ansiosid,tmtuki = tmtuki,putki = putki,outsider = outsider,max_age = max_age,laaja = laaja)
            tyoll_distrib,tyoll_distrib_bu = self.episodestats.comp_tyollistymisdistribs(ansiosid = ansiosid,tmtuki = tmtuki,putki = putki,outsider = outsider,max_age = max_age,laaja = laaja)

        #print(label)
        if plot_emp:
            self.plot_empdistribs(emp_distrib)
        if plot_bu:
            self.plot_unempdistribs_bu(unemp_distrib_bu)
            self.plot_tyolldistribs_both_bu(unemp_distrib_bu,tyoll_distrib_bu,max = max)
            return

        # kahden paneelin kuviot: kestojakauma | työllistymisen hasardi, poistumishasardi | työllistymisen hasardi vs. tutkimukset
        def panel(ax,f,**kw):
            plt.sca(ax) # plot_vlines_unemp ja xlim/ylim käyttävät nykyistä akselia
            f(fig = fig,ax = ax,**kw)
        def legend(ax):
            if ax.get_legend_handles_labels()[0]:
                ax.legend(frameon = False,fontsize = 8)

        fig,axs = plt.subplots(1,2,figsize = (14,5))
        panel(axs[0],lambda **kw: self.plot_unempdistribs(unemp_distrib,**kw))
        axs[0].set_title('Päättyneiden jaksojen kestojakauma')
        panel(axs[1],lambda **kw: self.plot_tyolldistribs_both(unemp_distrib,tyoll_distrib,max = max,kuva1 = True,kuva2 = False,kuva3 = False,**kw))
        axs[1].set_title('Työllistymisen hasardi')
        plt.tight_layout()
        if figname is not None:
            plt.savefig(figname+'unempdistribs.'+self.figformat, format = self.figformat)
        plt.show()

        fig,axs = plt.subplots(1,2,figsize = (14,5),sharey = True)
        panel(axs[0],lambda **kw: self.plot_tyolldistribs_both(unemp_distrib,tyoll_distrib,max = max,kuva1 = False,kuva2 = True,kuva3 = False,**kw))
        axs[0].set_title('Poistumishasardi')
        legend(axs[0])
        panel(axs[1],lambda **kw: self.plot_tyolldistribs_both(unemp_distrib,tyoll_distrib,max = max,kuva1 = False,kuva2 = False,kuva3 = True,**kw))
        axs[1].set_title('Työllistymisen hasardi ja tutkimukset')
        legend(axs[1])
        axs[1].tick_params(labelleft = True)
        plt.tight_layout()
        if figname is not None:
            plt.savefig(figname+'tyolldistribs.'+self.figformat, format = self.figformat)
        plt.show()

    def plot_irr(self,figname = '',grayscale = False):
        self.plot_aggirr()
        self.plot_aggirr(gender = 1)
        self.plot_aggirr(gender = 2)
        if self.episodestats.save_pop:
            self.episodestats.comp_irr()
        self.plot_irrdistrib(self.episodestats.infostats_irr_tyel_reduced,figname = figname+'_reduced',reduced = True,grayscale = grayscale)
        self.plot_irrdistrib(self.episodestats.infostats_irr_tyel_full,figname = figname+'_full',grayscale = grayscale)
        self.plot_irrdistrib(self.episodestats.infostats_irr_tyel_full,figname = figname+'_full_naiset',gender = 1,grayscale = grayscale)
        self.plot_irrdistrib(self.episodestats.infostats_irr_tyel_full,figname = figname+'_full_miehet',gender = 2,grayscale = grayscale)
        self.plot_irrdistrib(self.episodestats.infostats_irr_tyel_reduced,figname = figname+'_red_naiset',gender = 1,grayscale = grayscale,reduced = True)
        self.plot_irrdistrib(self.episodestats.infostats_irr_tyel_reduced,figname = figname+'_red_miehet',gender = 2,grayscale = grayscale,reduced = True)

    def plot_aggirr(self,gender = None):
        '''
        Laskee aggregoidun sisäisen tuottoasteen (IRR)
        Indeksointi puuttuu npv:n osalta
        Tuloksiin lisättävä inflaatio+palkkojen reaalikasvu = palkkojen nimellinen kasvu
        '''
        
        if not self.episodestats.save_pop:
            print('plot_aggirr: not enough data (save_pop = False)')
            return

        if gender is None:
            gendername = 'Kaikki'
        else:
            gendername = self.get_gendername(gender)

        agg_irr_tyel_full,agg_irr_tyel_reduced,agg_premium,agg_pensions_reduced,agg_pensions_full,maxnpv = self.episodestats.comp_aggirr(gender = gender,full = True)

        print('{}: aggregate irr tyel reduced {:.4f} % reaalisesti'.format(gendername,agg_irr_tyel_reduced))
        print('{}: aggregate irr tyel full {:.4f} % reaalisesti'.format(gendername,agg_irr_tyel_full))
        
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        fig,ax = plt.subplots()
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel('pension/premium')
        ax.plot(x[:-1],agg_pensions_full[:-1],label = 'työeläkemeno')
        ax.plot(x[:-1],agg_pensions_reduced[:-1],label = 'yhteensovitettu työeläkemeno')
        ax.plot(x[:-1],agg_premium[:-1],label = 'työeläkemaksu')
        ax.legend()
        plt.show()
        
    def compare_irr(self,cc2 = None,cc3 = None,cc4 = None,cc5 = None,cc6 = None,label1 = '',label2 = '',label3 = '',label4 = '',label5 = '',label6 = '',figname = '',grayscale = False):
        self.episodestats.comp_irr()
        full1 = self.episodestats.infostats_irr_tyel_full
        reduced1 = self.episodestats.infostats_irr_tyel_reduced
        full2 = None
        reduced2 = None
        full3 = None
        reduced3 = None
        full4 = None
        reduced4 = None
        full5 = None
        reduced5 = None
        full6 = None
        reduced6 = None
        if cc2 is not None:
            cc2.episodestats.comp_irr()
            full2 = cc2.episodestats.infostats_irr_tyel_full
            reduced2 = cc2.episodestats.infostats_irr_tyel_reduced
        if cc3 is not None:
            cc3.episodestats.comp_irr()
            full3 = cc3.episodestats.infostats_irr_tyel_full
            reduced3 = cc3.episodestats.infostats_irr_tyel_reduced
        if cc4 is not None:
            cc4.episodestats.comp_irr()
            full4 = cc4.episodestats.infostats_irr_tyel_full
            reduced4 = cc4.episodestats.infostats_irr_tyel_reduced
        if cc5 is not None:
            cc5.episodestats.comp_irr()
            full5 = cc5.episodestats.infostats_irr_tyel_full
            reduced5 = cc5.episodestats.infostats_irr_tyel_reduced
        if cc6 is not None:
            cc6.episodestats.comp_irr()
            full6 = cc6.episodestats.infostats_irr_tyel_full
            reduced6 = cc6.episodestats.infostats_irr_tyel_reduced
        
        self.compare_irrdistrib(cc2 = cc2,cc3 = cc3,cc4 = cc4,cc5 = cc5,cc6 = cc6,label1 = label1,label2 = label2,label3 = label3,label4 = label4,label5 = label5,label6 = label6,reduced = False,grayscale = grayscale)
        self.compare_irrdistrib(cc2 = cc2,cc3 = cc3,cc4 = cc4,cc5 = cc5,cc6 = cc6,figname = figname+'_reduced',reduced = True,label1 = label1,label2 = label2,label3 = label3,label4 = label4,label5 = label5,label6 = label6,grayscale = grayscale)
        self.compare_irrdistrib(cc2 = cc2,cc3 = cc3,cc4 = cc4,cc5 = cc5,cc6 = cc6,figname = figname+'_full_naiset',label1 = label1,label2 = label2,label3 = label3,label4 = label4,label5 = label5,label6 = label6,reduced = False,gender = 1,grayscale = grayscale)
        self.compare_irrdistrib(cc2 = cc2,cc3 = cc3,cc4 = cc4,cc5 = cc5,cc6 = cc6,figname = figname+'_full_miehet',label1 = label1,label2 = label2,label3 = label3,label4 = label4,label5 = label5,label6 = label6,reduced = False,gender = 2,grayscale = grayscale)

    def filter_irrdistrib(self,cc,gender = None,reduced = False):
        '''
        Suodata irrit sukupuolen mukaan
        '''
        mortstate = self.env.unwrapped.get_mortstate()
        
        if reduced:
            irr_distrib = cc.episodestats.infostats_irr_tyel_reduced
        else:
            irr_distrib = cc.episodestats.infostats_irr_tyel_full
        
        gendername = self.get_gendername(gender)
        gendermask = cc.episodestats.get_gendermask(gender,time = False) # (n_pop,1) kuten irr-taulukot
        #if gender is None:
        #    gendermask = np.ones_like(irr_distrib)
        #else:
        #    if gender== 1: # naiset
        #        gendermask = cc.episodestats.infostats_group>2
        #    else: # miehet
        #        gendermask = cc.episodestats.infostats_group<3
                
                
        nanmask = ma.mask_or(np.isnan(irr_distrib),gendermask.astype(bool))
        #nanmask = (np.isnan(irr_distrib).astype(int)+gendermask.astype(int)).astype(bool)
        v2_irrdata = ma.array(irr_distrib,mask = nanmask)
        v2data = v2_irrdata.compressed() # nans dropped
        
        return v2data

    def compare_takuu_kansanelake(self):
        suhde,n_minus,lkm_takuuelake,lkm_kansanelake = self.episodestats.comp_pop_takuuelake()
        print('Kansaneläkkeen saajia {:.2f} tukineljännesvuotta'.format(lkm_kansanelake))
        print('Takuueläkkeen saajia {:.2f} tukineljännesvuotta'.format(lkm_takuuelake))
        print('Takuueläke > 0, kansaneläke = 0, lkm {:.2f} tukineljännesvuotta'.format(n_minus))
        print('Takuueläke / Kansaneläke {:.2f} %'.format(100*suhde))
    
    def get_gendername(self,gender):
        if gender is None:
            gendername = ''
        else:
            if gender== 1: # naiset
                gendername = ' (Naiset)'
            else: # miehet
                gendername = ' (Miehet)'
                
        return gendername

    def plot_irrdistrib(self,irr_distrib,grayscale = True,figname = '',reduced = False,gender = None):
        if grayscale:
            plt.style.use('grayscale')
            plt.rcParams['figure.facecolor'] = 'white' # Or any suitable colour...

        mortstate = self.env.unwrapped.get_mortstate()
        
        gendername = self.get_gendername(gender)
        gendermask = self.episodestats.get_gendermask(gender,time = False) # (n_pop,1) kuten irr-taulukot
        
        nanmask = ma.mask_or(np.isnan(irr_distrib),gendermask.astype(bool))
        #nanmask = (np.isnan(irr_distrib).astype(int)+gendermask.astype(int)).astype(bool)
        v2_irrdata = ma.array(irr_distrib,mask = nanmask)
        v2data = v2_irrdata.compressed() # nans dropped
        
        ika = 65
        alivemask = self.episodestats.popempstate[self.map_age(ika),:] != mortstate
        alivemask = np.reshape(alivemask,(-1,1))
        alivemask = ma.mask_or(alivemask,gendermask.astype(bool))
        #alivemask = (alivemask.astype(int)*gendermask.astype(int)).astype(bool)
        
        #nan_alivemask = alivemask*nanmask[:,0]
        #nanalive_irrdata = ma.array(irr_distrib,mask = nan_alivemask)
        #nanalive_data = nanalive_irrdata.compressed() # nans dropped

        if reduced:
            print('\nTyel-irr huomioiden kansan- ja takuueläkkeen yhteensovitus'+gendername)
        else:
            print('\nTyel-irr ILMAN kansan- ja takuueläkkeen yhteensovitusta'+gendername)

        #fig,ax = plt.subplots()
        #ax.set_xlabel('Sisäinen tuottoaste [%]')
        #lbl = ax.set_ylabel('Taajuus')
        #x = np.linspace(-7,7,100)
        #scaled,x2 = np.histogram(irr_distrib,x)
        #ax.bar(x2[1:-1],scaled[1:],align = 'center')
        #if figname is not None:
        #    plt.savefig(figname+'irrdistrib.'+self.figformat, bbox_inches = 'tight', format = self.figformat)
        #plt.show()

        self.plot_one_irrdistrib(v2data,label1 = 'Sisäinen tuotto [%]')

        # v2
        print('Kaikki havainnot ilman NaNeja:\n- Keskimääräinen irr {:.3f} % reaalisesti'.format(np.mean(v2data)))
        print('- Mediaani irr {:.3f} % reaalisesti'.format(np.median(v2data)))
        print('- Nans {} %'.format(100*np.sum(np.isnan(irr_distrib))/irr_distrib.shape[0]))

        # kaikki havainnot
        percent_m50 = 100*np.true_divide((irr_distrib  <= -50).sum(axis = 0),irr_distrib.shape[0])[0]
        percent_m10 = 100*np.true_divide((irr_distrib  <= -10).sum(axis = 0),irr_distrib.shape[0])[0]
        percent_0 =   100*np.true_divide((irr_distrib  <= 0).sum(axis = 0),irr_distrib.shape[0])[0]
        percent_p10 = 100*np.true_divide((irr_distrib  >= 10).sum(axis = 0),irr_distrib.shape[0])[0]
        print(f'Kaikki havainnot\nOsuudet\n- irr < -50% {percent_m50:.2f} %:lla\n- irr < -10% {percent_m10:.2f} %')
        print(f'- irr < 0% {percent_0:.2f} %:lla\n- irr > 10% {percent_p10:.2f} %\n')
        
        # v2
        percent_m50 = 100*((v2data  <= -50).sum(axis = 0)/v2data.shape[0])
        percent_m10 = 100*((v2data  <= -10).sum(axis = 0)/v2data.shape[0])
        percent_0 =   100*((v2data  <= 0).sum(axis = 0)/v2data.shape[0])
        percent_p10 = 100*((v2data  >= 10).sum(axis = 0)/v2data.shape[0])
        print(f'Ilman NaNeja\nOsuudet\n- irr < -50% {percent_m50:.2f} %:lla\n- irr < -10% {percent_m10:.2f} %')
        print(f'- irr < 0% {percent_0:.2f} %:lla\n- irr > 10% {percent_p10:.2f} %\n')

        count = (np.sum(self.episodestats.infostats_pop_paidpension,axis = 0)<0.1).sum(axis = 0)
        percent = np.true_divide(count,irr_distrib.shape[0])
        print('Osuus mikään eläke ei lainkaan maksussa {:.2f} %'.format(100*percent))
        
        no_pension = (np.sum(self.episodestats.infostats_pop_tyoelake,axis = 0)<0.1)
        count = no_pension.sum(axis = 0)
        percent = np.true_divide(count,irr_distrib.shape[0])
        print('Osuus työeläkettä ei lainkaan maksussa {:.2f} %'.format(100*percent))
        
        nopremium = (np.sum(self.episodestats.infostats_tyelpremium,axis = 0)<0.1)
        count = nopremium.sum(axis = 0)
        percent = np.true_divide(count,irr_distrib.shape[0])
        print('Osuus työeläke ei lainkaan maksua maksettu {:.2f} %'.format(100*percent))
        
        count = (np.sum(self.episodestats.infostats_paid_tyel_pension,axis = 0)<0.1).sum(axis = 0)
        percent = np.true_divide(count,irr_distrib.shape[0])
        print('Osuus työeläke ei vastinetta maksulle {:.2f} %'.format(100*percent))
        
        nopp = no_pension*nopremium
        count = nopp.sum(axis = 0)
        percent = np.true_divide(count,irr_distrib.shape[0])
        print('Osuus työeläke ei lainkaan maksua eikä maksettua eläkettä {:.2f} %'.format(100*percent))

        print('\nOsuudet\n')
        # elossa ikävuonna ika ja valitun sukupuolen henkilöt
        selected = ~self.episodestats.get_alivemask()[self.map_age(ika),:] & ~gendermask.astype(bool).ravel() # Suomessa elossa
        n_selected = max(1,np.sum(selected))
        arri = (self.episodestats.infostats_pop_paidpension[self.map_age(ika),:]<0.1) & selected
        percent = np.true_divide(np.sum(arri),n_selected)
        print('{}v osuus eläke ei maksussa, ei kuollut {:.2f} %'.format(ika,100*percent))

        count = np.sum((np.sum(self.episodestats.infostats_pop_tyoelake,axis = 0)<0.1) & selected)
        percent = np.true_divide(count,n_selected)
        print('{}v osuus ei työeläkekarttumaa, ei kuollut {:.2f} %'.format(ika,100*percent))

        kuolleet = self.comp_cum_mortality(list(range(self.n_groups))) # 18 v jälkeen, ulkomailla asuvat eivät ole kuolleita
        print('{}v osuus kuolleet {:.2f} % '.format(ika,kuolleet[self.map_age(ika)]))
        print('Lopussa osuus kuolleet {:.2f} % '.format(kuolleet[-1]))
        
    def plot_one_irrdistrib(self,irr_distrib1,label1 = '1',
                                 irr2 = None,label2 = '2',
                                 irr3 = None,label3 = '2',
                                 irr4 = None,label4 = '2',
                                 irr5 = None,label5 = '2',
                                 irr6 = None,label6 = '2',
                                 grayscale = False,figname = ''):
        if grayscale:
            plt.style.use('grayscale')
            plt.rcParams['figure.facecolor'] = 'white' # Or any suitable colour...
        
        df1 = pd.DataFrame(irr_distrib1,columns = ['Sisäinen tuottoaste [%]'])
        df1.loc[:,'label'] = label1
        if irr2 is not None:
            df2 = pd.DataFrame(irr2,columns = ['Sisäinen tuottoaste [%]'])
            df2.loc[:,'label'] = label2
            df1 = pd.concat([df1,df2],ignore_index = True, sort = False)
        if irr3 is not None:
            df2 = pd.DataFrame(irr3,columns = ['Sisäinen tuottoaste [%]'])
            df2.loc[:,'label'] = label3
            df1 = pd.concat([df1,df2],ignore_index = True, sort = False)
        if irr4 is not None:
            df2 = pd.DataFrame(irr4,columns = ['Sisäinen tuottoaste [%]'])
            df2.loc[:,'label'] = label4
            df1 = pd.concat([df1,df2],ignore_index = True, sort = False)
        if irr5 is not None:
            df2 = pd.DataFrame(irr5,columns = ['Sisäinen tuottoaste [%]'])
            df2.loc[:,'label'] = label5
            df1 = pd.concat([df1,df2],ignore_index = True, sort = False)
        if irr6 is not None:
            df2 = pd.DataFrame(irr6,columns = ['Sisäinen tuottoaste [%]'])
            df2.loc[:,'label'] = label6
            df1 = pd.concat([df1,df2],ignore_index = True, sort = False)

        sns.displot(df1, x = "Sisäinen tuottoaste [%]", hue = "label", kind = "kde", fill = True,gridsize = 10000, bw_adjust = .05)
        plt.xlim(-10, 10)
        if figname is not None:
            plt.savefig(figname+'_kde.'+self.figformat, format = self.figformat)
        plt.show()
        
        sns.displot(df1, x = "Sisäinen tuottoaste [%]", hue = "label", stat = "density", fill = True,common_norm = False)
        plt.xlim(-10, 10)
        if figname is not None:
            plt.savefig(figname+'density.'+self.figformat, format = self.figformat)
        plt.show()

    def compare_gender_irr(self,figname = None,reduced = False,grayscale = False):
        self.episodestats.comp_irr()
        irr1 = self.filter_irrdistrib(self,reduced = reduced,gender = 1)
        irr2 = self.filter_irrdistrib(self,reduced = reduced,gender = 2)

        display(irr1)
        display(irr2)

        self.plot_one_irrdistrib(irr1,label1 = 'naiset',irr2 = irr2,label2 = 'miehet',
                                 grayscale = grayscale,figname = figname)

    def compare_reduced_irr(self,figname = None,gender = None,grayscale = False):
        self.episodestats.comp_irr()
        irr1 = self.filter_irrdistrib(self,reduced = True,gender = gender)
        irr2 = self.filter_irrdistrib(self,reduced = False,gender = gender)

        display(irr1)
        display(irr2)

        self.plot_one_irrdistrib(irr1,label1 = 'Yhteensovitettu',irr2 = irr2,label2 = 'Pelkkä työeläke',
                                 grayscale = grayscale,figname = figname)
        
    def compare_irrdistrib(self,cc2 = None,cc3 = None,cc4 = None,cc5 = None,cc6 = None,
            label1 = '',label2 = '',label3 = '',label4 = '',label5 = '',label6 = '',figname = None,reduced = False,gender = None,grayscale = False):
        if grayscale:
            plt.style.use('grayscale')
            plt.rcParams['figure.facecolor'] = 'white' # Or any suitable colour...

        gendername = self.get_gendername(gender)
        if reduced:
            print('\nTyel-irr huomioiden kansan- ja takuueläkkeen yhteensovitus'+gendername)
        else:
            print('\nTyel-irr ILMAN kansan- ja takuueläkkeen yhteensovitusta'+gendername)
            
        irr_distrib = self.filter_irrdistrib(self,reduced = reduced,gender = gender)
        aggirr,aggirr_reduced = self.episodestats.comp_aggirr()
        print(f'Aggregate irr for {label1}: {aggirr} (reduced {aggirr_reduced})')
        irr2 = None
        irr3 = None
        irr4 = None
        irr5 = None
        irr6 = None
        if cc2 is not None:
            irr2 = self.filter_irrdistrib(cc2,reduced = reduced,gender = gender)
            aggirr,aggirr_reduced = cc2.episodestats.comp_aggirr()
            print(f'Aggregate irr for {label2}: {aggirr} (reduced aggirr_reduced)')
        if cc3 is not None:
            irr3 = self.filter_irrdistrib(cc3,reduced = reduced,gender = gender)
            aggirr,aggirr_reduced = cc3.episodestats.comp_aggirr()
            print(f'Aggregate irr for {label3}: {aggirr} (reduced aggirr_reduced)')
        if cc4 is not None:
            irr4 = self.filter_irrdistrib(cc4,reduced = reduced,gender = gender)
            aggirr,aggirr_reduced = cc4.episodestats.comp_aggirr()
            print(f'Aggregate irr for {label4}: {aggirr} (reduced aggirr_reduced)')
        if cc5 is not None:
            irr5 = self.filter_irrdistrib(cc5,reduced = reduced,gender = gender)
            aggirr,aggirr_reduced = cc5.episodestats.comp_aggirr()
            print(f'Aggregate irr for {label5}: {aggirr} (reduced aggirr_reduced)')
        if cc6 is not None:
            irr6 = self.filter_irrdistrib(cc6,reduced = reduced,gender = gender)
            aggirr,aggirr_reduced = cc6.episodestats.comp_aggirr()
            print(f'Aggregate irr for {label6}: {aggirr} (reduced aggirr_reduced)')


        self.plot_one_irrdistrib(irr_distrib,label1 = label1,
                                 irr2 = irr2,label2 = label2,
                                 irr3 = irr3,label3 = label3,
                                 irr4 = irr4,label4 = label4,
                                 irr5 = irr5,label5 = label5,
                                 irr6 = irr6,label6 = label6,
                                 grayscale = grayscale,figname = figname)
                                 
    def plot_scaled_irr(self,label = '',figname = None,reduced = False,gender = None,grayscale = False):
        '''
        Laskee annetulla maksulla irr:t eri maksuille skaalaamalla
        '''
        if grayscale:
            plt.style.use('grayscale')
            plt.rcParams['figure.facecolor'] = 'white' # Or any suitable colour...

        irr_distrib = self.filter_irrdistrib(self,gender = gender)
        aggirr,aggirr_reduced,agg_premium,agg_pensions_reduced,agg_pensions_full,maxnpv = self.episodestats.comp_aggirr(full = True)
        print(f'Aggregate irr for {label}: {aggirr} (reduced {aggirr_reduced})')
        
        x = np.arange(0.01,0.35,0.01)
        agg_irr_tyel_full = np.zeros_like(x)
        agg_irr_tyel_reduced = np.zeros_like(x)
        for m,r in enumerate(x):
            agg_premium2 = agg_premium*r/0.244
            agg_irr_tyel_full[m] = self.reaalinen_palkkojenkasvu*100+self.episodestats.comp_annual_irr(maxnpv,agg_premium2,agg_pensions_full)
            agg_irr_tyel_reduced[m] = self.reaalinen_palkkojenkasvu*100+self.episodestats.comp_annual_irr(maxnpv,agg_premium2,agg_pensions_reduced)
            
        df1 = pd.DataFrame(agg_irr_tyel_full,columns = ['pelkkä työeläke'])
        df1.loc[:,'x'] = x
        df1.loc[:,'yhteensovitettu'] = agg_irr_tyel_reduced
            
        ps = np.zeros_like(agg_irr_tyel_full)+1.6
        
        if reduced:
            lineplot(x*100,agg_irr_tyel_full,y2 = agg_irr_tyel_reduced,y3 = ps,xlim = [10,30],ylim = [-1,6],
                ylabel = 'sisäinen tuotto [%]',xlabel = 'maksutaso [% palkoista]',selite = True,
                label = 'Pelkkä työeläke',label2 = 'Yhteensovitettu eläke',label3 = 'Palkkasumman kasvu',figname = figname)
        else:
            lineplot(x*100,agg_irr_tyel_full,y2 = ps,xlim = [10,30],ylim = [-1,6],
                ylabel = 'sisäinen tuotto [%]',xlabel = 'maksutaso [% palkoista]',selite = True,
                label = 'Pelkkä työeläke',label2 = 'Palkkasumman kasvu',figname = figname)

    def plot_img(self,img,xlabel = "eläke",ylabel = "Palkka",title = "Employed"):
        fig, ax = plt.subplots()
        im = ax.imshow(img)
        heatmap = plt.pcolor(img)
        plt.colorbar(heatmap)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        plt.title(title)
        plt.show()

    def scatter_density(self,x,y,label1 = '',label2 = ''):
        # Calculate the point density
        xy = np.vstack([x,y])
        z = gaussian_kde(xy)(xy)

        # Sort the points by density, so that the densest points are plotted last
        #idx = z.argsort()
        #x, y, z = x[idx], y[idx], z[idx]
        fig,ax = plt.subplots()
        ax.scatter(x,y,c = z)
        ax.set_xlabel(label1)
        ax.set_ylabel(label2)
        #plt.legend()
#        plt.title('number of agents by pension level')
        plt.show()

    def plot_Vk(self,k,getV = None):
        obsV = np.zeros(((self.n_time,1)))

        #obsV[-1] = self.poprewstate[-1,k]
        for t in range(self.n_time-2,-1,-1):
            obsV[t] = self.poprewstate[t+1,k]+self.gamma*obsV[t+1]
            rewerr = self.poprewstate[t+1,k]-self.pop_predrew[t+1,k]
            delta = obsV[t]-self.aveV[t+1,k]
            wage = self.episodestats.infostats_pop_wage[t,k]
            old_wage = self.episodestats.infostats_pop_wage[max(0,t-1),k]
            age = self.map_t_to_age(t)
            old_age = int(self.map_t_to_age(max(0,t-1)))
            emp = self.episodestats.popempstate[t,k]
            predemp = self.episodestats.popempstate[max(0,t-1),k]
            pen = self.episodestats.infostats_pop_pension[t,k]
            predwage = self.env.wage_process_mean(old_wage,old_age,state = predemp)
            print(f'{age}: {obsV[t]:.4f} vs {self.aveV[t+1,k]:.4f} d {delta:.4f} re {rewerr:.6f} in state {emp} ({k},{wage:.2f},{pen:.2f}) ({predwage:.2f}) ({self.poprewstate[t+1,k]:.5f},{self.pop_predrew[t+1,k]:.5f})')


        err = obsV-self.aveV[t,k]
        obsV_error = np.abs(obsV-self.aveV[t,k])


    def plot_Vstats(self):
        if getattr(self.episodestats,'aveV',None) is None:
            print('plot_Vstats: arvofunktion ennusteita (aveV) ei ole tallennettu; ne tallentuvat vain minimal-tilassa')
            return
        obsV = np.zeros((self.n_time,self.episodestats.n_pop))
        obsVemp = np.zeros((self.n_time,3))
        obsVemp_error = np.zeros((self.n_time,3))
        obsVemp_abserror = np.zeros((self.n_time,3))

        obsV[self.n_time-1,:] = self.episodestats.poprewstate[self.n_time-1,:]
        for t in range(self.n_time-2,0,-1):
            obsV[t,:] = self.episodestats.poprewstate[t,:]+self.gamma*obsV[t+1,:]
            delta = obsV[t,:]-self.episodestats.aveV[t,:]
            for k in range(self.episodestats.n_pop):
                if np.abs(delta[k])>0.2:
                    wage = self.episodestats.infostats_pop_wage[t,k]
                    pen = self.episodestats.infostats_pop_pension[t,k]

            for state in range(2):
                s = np.asarray(self.episodestats.popempstate[t,:]== state).nonzero()
                obsVemp[t,state] = np.mean(obsV[t,s])
                obsVemp_error[t,state] = np.mean(obsV[t,s]-self.episodestats.aveV[t,s])
                obsVemp_abserror[t,state] = np.mean(np.abs(obsV[t,s]-self.episodestats.aveV[t,s]))

        err = obsV[:self.n_time]-self.episodestats.aveV
        obsV_error = np.abs(err)

        mean_obsV = np.mean(obsV,axis = 1)
        mean_predV = np.mean(self.episodestats.aveV,axis = 1)
        mean_abs_errorV = np.mean(np.abs(err),axis = 1)
        mean_errorV = np.mean(err,axis = 1)
        fig,ax = plt.subplots()
        ax.plot(mean_abs_errorV[1:],label = 'abs. error')
        ax.plot(mean_errorV[1:],label = 'error')
        ax.plot(np.max(err,axis = 1),label = 'max')
        ax.plot(np.min(err,axis = 1),label = 'min')
        ax.set_xlabel('time')
        ax.set_ylabel('error (pred-obs)')
        plt.legend()
        plt.show()

        fig,ax = plt.subplots()
        ax.plot(mean_obsV[1:],label = 'observed')
        ax.plot(mean_predV[1:],label = 'predicted')
        ax.set_xlabel('time')
        ax.set_ylabel('V')
        plt.legend()
        plt.show()

        fig,ax = plt.subplots()
        ax.plot(obsVemp[1:,0],label = 'state 0')
        ax.plot(obsVemp[1:,1],label = 'state 1')
        ax.set_xlabel('time')
        ax.set_ylabel('V')
        plt.legend()
        plt.show()

        fig,ax = plt.subplots()
        ax.plot(obsVemp_error[1:,0],label = 'state 0')
        ax.plot(obsVemp_error[1:,1],label = 'state 1')
        ax.set_xlabel('time')
        ax.set_ylabel('error')
        plt.legend()
        plt.show()

        fig,ax = plt.subplots()
        ax.plot(obsVemp_abserror[1:,0],label = 'state 0')
        ax.plot(obsVemp_abserror[1:,1],label = 'state 1')
        ax.set_xlabel('time')
        ax.set_ylabel('error')
        plt.legend()
        plt.show()

    def render(self,load = None,figname = None,grayscale = False):
        if load is not None:
            self.load_sim(load)

        self.plot_results(figname = figname,grayscale = grayscale)

    def render_groups(self,load = None,figname = None,grayscale = False):
        if load is not None:
            self.load_sim(load)

        self.plot_results_groups(figname = figname,grayscale = grayscale)

    def compare_simfig_no8(self,cc2,label1 = 'perus',label2 = 'vaihtoehto',grayscale = True,figname = None,dash = False,palette_EK = True):
        if grayscale:
            plt.style.use('grayscale')
            plt.rcParams['figure.facecolor'] = 'white' # Or any suitable colour...

        if palette_EK:
            csfont,pal = setup_EK_fonts()
        else:
            csfont = {}

        diff_emp = self.state_ratio_diff(cc2) # tiedostoissa voi olla eri määrä tilastotiloja (v12: 18-20)
        diff_emp = diff_emp*100
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        real1 = self.episodestats.comp_presentvalue()
        real2 = cc2.episodestats.comp_presentvalue()
        mean_real1 = np.mean(real1,axis = 1)
        mean_real2 = np.mean(real2,axis = 1)
        initial1 = np.mean(real1[1,:])
        initial2 = np.mean(real2[1,:])

        fig,ax = plt.subplots(2,2)

        self.compare_disab(cc = cc2, xstart = None,xend = None, label1 = label1,label2 = label2,ax=ax[1,0])

        emp_htv1 = np.sum(self.episodestats.emp_htv,axis = 1)
        emp_htv2 = np.sum(cc2.episodestats.emp_htv,axis = 1)

        if self.minimal>0:
            s = 20
            e = 70
        else:
            s = 21
            e = 60 #63.5

        tyoll_osuus1,htv_osuus1,tyot_osuus1,kokotyo_osuus1,osatyo_osuus1 = \
            self.episodestats.comp_employed_ratio(self.episodestats.empstate,emp_htv = emp_htv1)
        tyoll_osuus2,htv_osuus2,tyot_osuus2,kokotyo_osuus2,osatyo_osuus2 = \
            cc2.episodestats.comp_employed_ratio(cc2.episodestats.empstate,emp_htv = emp_htv2)
        htv1,tyolliset1,tyottomat1,osatyolliset1,kokotyolliset1,tyollaste1,osatyolaste1,kokotyolaste1,tyottomyys_aste1 = \
            self.episodestats.comp_tyollisyys_stats(self.episodestats.empstate,scale_time = True,start = s,end = e,emp_htv = emp_htv1,agegroups = False)
        htv2,tyolliset2,tyottomat2,osatyolliset2,kokotyolliset2,tyollaste2,osatyolaste2,kokotyolaste2,tyottomyys_aste2 = \
            cc2.episodestats.comp_tyollisyys_stats(cc2.episodestats.empstate,scale_time = True,start = s,end = e,emp_htv = emp_htv2,agegroups = False)

        tyollaste1 = tyollaste1*100
        tyollaste2 = tyollaste2*100
        tyotaste1 = tyottomyys_aste1*100 # työttömät/(työlliset+työttömät) samalla ikävälillä s-e
        tyotaste2 = tyottomyys_aste2*100
        tyovoimatutk_tyollaste = self.empstats.get_tyollisyysaste_tyovoimatutkimus(self.year)
        tyovoimatutk_tytaste = self.empstats.get_tyottomyysaste_tyovoimatutkimus(self.year)
        tyossakayntitutk_tyollaste = self.empstats.get_tyollisyysaste_tyossakayntitutkimus(self.year)
        tyossakayntitutk_tytaste = self.empstats.get_tyottomyysaste_tyossakayntitutkimus(self.year)

        htv1_full,tyolliset1_full,tyottomat1_full,osata1_full,kokota1_full,tyollaste1_full,osatyo_osuus1_full,kokotyo_osuus1_full,tyot_osuus1_full,tyot_aste1 = \
            self.episodestats.comp_tyollisyys_stats(self.episodestats.empstate,scale_time = True,start = 18,end = 75,emp_htv = emp_htv1,agegroups = True)
        htv2_full,tyolliset2_full,tyottomat2_full,osata2_full,kokota2_full,tyollaste2_full,osatyo_osuus2_full,kokotyo_osuus2_full,tyot_osuus2_full,tyot_aste2 = \
            cc2.episodestats.comp_tyollisyys_stats(cc2.episodestats.empstate,scale_time = True,start = 18,end = 75,emp_htv = emp_htv2,agegroups = True)
        x_full = self.min_age+np.arange(tyollaste1_full.shape[0])*self.timestep # rivit 18-75 v
        haj1 = self.episodestats.comp_uncertainty(self.episodestats.empstate,emp_htv = emp_htv1)
        haj2 = cc2.episodestats.comp_uncertainty(cc2.episodestats.empstate,emp_htv = emp_htv2)

        ansiosid_osuus1,tm_osuus1 = self.episodestats.comp_unemployed_detailed(self.episodestats.empstate)
        ansiosid_osuus2,tm_osuus2 = cc2.episodestats.comp_unemployed_detailed(cc2.episodestats.empstate)

        if dash:
            ls = '--'
        else:
            ls = None

        lineplot(x_full,100*tyollaste1_full,y2 = 100*tyollaste2_full,xlim = [20,75],ylim = [0,100],label = label1,label2 = label2,
                 xlabel = self.labels['age'],ylabel = self.labels['tyollisyysaste %'],selite = True,ax=ax[0,0],show=False)

        self.plot_gender_emp(cc = cc2,diff = False,label1 = label1,label2 = label2,ax=ax[1,1])
        #self.plot_gender_emp(cc = cc2,diff = True,label1 = label1,label2 = label2)

        ax[0,1].set_xlabel(self.labels['age'])
        ax[0,1].set_ylabel(self.labels['tyottomyysaste'])
        ax[0,1].plot(x_full,100*tyot_osuus1_full,label = label1)
        ax[0,1].plot(x_full,100*tyot_osuus2_full,ls = ls,label = label2)
        ax[0,1].legend()

        # fig,ax = plt.subplots()
        # ax.set_xlabel(self.labels['age'])
        # ax.set_ylabel('Osatyö [%]')
        # ax.plot(x_full,100*osatyo_osuus1_full,label = label1)
        # ax.plot(x_full,100*osatyo_osuus2_full,ls = ls,label = label2)
        # ax.set_ylim([0,100])
        # ax.legend()
        if figname is not None:
            plt.savefig(figname+'_no8.'+self.figformat, format = self.figformat)
        plt.show()

        if self.episodestats.save_pop and cc2.episodestats.save_pop: # molemmissa henkilötason tiedot
            unemp_distrib,emp_distrib,unemp_distrib_bu = self.episodestats.comp_empdistribs(ansiosid = True,tmtuki = True,putki = True,outsider = False)
            tyoll_distrib,tyoll_distrib_bu = self.episodestats.comp_tyollistymisdistribs(ansiosid = True,tmtuki = True,putki = True,outsider = False)
            unemp_distrib2,emp_distrib2,unemp_distrib_bu2 = cc2.episodestats.comp_empdistribs(ansiosid = True,tmtuki = True,putki = True,outsider = False)
            tyoll_distrib2,tyoll_distrib_bu2 = cc2.episodestats.comp_tyollistymisdistribs(ansiosid = True,tmtuki = True,putki = True,outsider = False)

            self.plot_compare_empdistribs(emp_distrib,emp_distrib2,label1 = label1,label2 = label2)
            if self.language== 'English':
                print('Jakauma ansiosidonnainen+tmtuki+putki, no max age')
            else:
                print('Jakauma ansiosidonnainen+tmtuki+putki, no max age')
            self.plot_compare_unempdistribs(unemp_distrib,unemp_distrib2,label1 = label1,label2 = label2)
            self.plot_compare_unempdistribs(unemp_distrib,unemp_distrib2,label1 = label1,label2 = label2,logy = False)
            self.plot_compare_unempdistribs(unemp_distrib,unemp_distrib2,label1 = label1,label2 = label2,logy = False,diff = True)
            self.plot_compare_tyolldistribs(unemp_distrib,tyoll_distrib,unemp_distrib2,tyoll_distrib2,tyollistyneet = False,label1 = label1,label2 = label2)
            self.plot_compare_tyolldistribs(unemp_distrib,tyoll_distrib,unemp_distrib2,tyoll_distrib2,tyollistyneet = True,label1 = label1,label2 = label2)

            unemp_distrib,emp_distrib,unemp_distrib_bu = self.episodestats.comp_empdistribs(ansiosid = True,tmtuki = True,putki = True,outsider = False,max_age = 54)
            tyoll_distrib,tyoll_distrib_bu = self.episodestats.comp_tyollistymisdistribs(ansiosid = True,tmtuki = True,putki = True,outsider = False,max_age = 54)
            unemp_distrib2,emp_distrib2,unemp_distrib_bu2 = cc2.episodestats.comp_empdistribs(ansiosid = True,tmtuki = True,putki = True,outsider = False,max_age = 54)
            tyoll_distrib2,tyoll_distrib_bu2 = cc2.episodestats.comp_tyollistymisdistribs(ansiosid = True,tmtuki = True,putki = True,outsider = False,max_age = 54)

            self.plot_compare_empdistribs(emp_distrib,emp_distrib2,label1 = label1,label2 = label2)
            if self.language== 'English':
                print('Jakauma ansiosidonnainen+tmtuki+putki, max age 54')
            else:
                print('Jakauma ansiosidonnainen+tmtuki+putki, max age 54')
            self.plot_compare_unempdistribs(unemp_distrib,unemp_distrib2,label1 = label1,label2 = label2)
            self.plot_compare_tyolldistribs(unemp_distrib,tyoll_distrib,unemp_distrib2,tyoll_distrib2,tyollistyneet = False,label1 = label1,label2 = label2)
            self.plot_compare_tyolldistribs(unemp_distrib,tyoll_distrib,unemp_distrib2,tyoll_distrib2,tyollistyneet = True,label1 = label1,label2 = label2)

        if self.episodestats.save_pop and cc2.episodestats.save_pop: # molemmissa henkilötason tiedot
            print(label2)
            keskikesto = self.episodestats.comp_unemp_durations(return_q = False)
            self.plot_unemp_durdistribs(keskikesto)

            print(label1)
            keskikesto = cc2.episodestats.comp_unemp_durations(return_q = False)
            self.plot_unemp_durdistribs(keskikesto)

            tyoll_virta,tyot_virta = self.episodestats.comp_virrat(ansiosid = True,tmtuki = True,putki = True,outsider = False)
            tyoll_virta2,tyot_virta2 = cc2.episodestats.comp_virrat(ansiosid = True,tmtuki = True,putki = True,outsider = False)
            self.plot_compare_virrat(tyoll_virta,tyoll_virta2,virta_label = 'Työllisyys',label1 = label1,label2 = label2)
            self.plot_compare_virrat(tyot_virta,tyot_virta2,min_time = 40,max_time = 64,virta_label = 'Työttömyys',label1 = label1,label2 = label2)
            self.plot_compare_virrat(tyot_virta,tyot_virta2,min_time = 55,max_time = 64,virta_label = 'Työttömyys',label1 = label1,label2 = label2)

            tyoll_virta,tyot_virta = self.episodestats.comp_virrat(ansiosid = True,tmtuki = False,putki = True,outsider = False)
            tyoll_virta2,tyot_virta2 = cc2.episodestats.comp_virrat(ansiosid = True,tmtuki = False,putki = True,outsider = False)
            self.plot_compare_virrat(tyot_virta,tyot_virta2,min_time = 40,max_time = 64,virta_label = 'ei-tm-Työttömyys',label1 = label1,label2 = label2)
            self.plot_compare_virrat(tyot_virta,tyot_virta2,min_time = 55,max_time = 64,virta_label = 'ei-tm-Työttömyys',label1 = label1,label2 = label2)

            tyoll_virta,tyot_virta = self.episodestats.comp_virrat(ansiosid = False,tmtuki = True,putki = True,outsider = False)
            tyoll_virta2,tyot_virta2 = cc2.episodestats.comp_virrat(ansiosid = False,tmtuki = True,putki = True,outsider = False)
            self.plot_compare_virrat(tyot_virta,tyot_virta2,min_time = 40,max_time = 64,virta_label = 'tm-Työttömyys',label1 = label1,label2 = label2)
            self.plot_compare_virrat(tyot_virta,tyot_virta2,min_time = 55,max_time = 64,virta_label = 'tm-Työttömyys',label1 = label1,label2 = label2)


    def emtr_havainnot(self,emtr,paino = None):
        '''
        Maskaamattomat havainnot ilman NaN-arvoja ja niiden painot
        '''
        nc = ma.masked_where(np.isnan(emtr), emtr)
        w = np.ones(nc.shape) if paino is None else np.asarray(paino,dtype = float)
        return nc.compressed(),w[~ma.getmaskarray(nc)]

    def plot_density(self,emtr,figname = None,etla_x_emtr = None,etla_emtr = None,xlabel = 'EMTR',foretitle = 'in all states:',
                     text_in_title=True,plot_mean=True,bins=101,ax=None,paino=None):
        '''
        Jakauma; paino: havaintojen ryhmäpainot (sama muoto kuin emtr), None = kaikki yhtä suuria
        '''
        axvcolor = 'gray'
        lstyle = '--'
        if ax is None:
            fig,ax = plt.subplots()
            noshow = False
        else:
            noshow = True
        nc,w = self.emtr_havainnot(emtr,paino)
        bins = np.arange(-0.5,100.5,2)
        bins2 = np.arange(-0.5,100.5,1)
        ax.hist(nc,density = True,bins = bins,weights = w)
        ax.set_xlabel(xlabel)
        ax.set_ylabel('Density')

        if nc.shape[0]>0:
            counts, bins = np.histogram(nc,bins = bins,range = (-0.5,100.5),weights = w)
            #plt.stairs(counts/nc.shape[0], bins)
            ka = painotettu_keskiarvo(nc,w)
            med = painotettu_mediaani(nc,w)
            ax.set_xlabel(xlabel)
            ax.set_ylabel('Density')
            if etla_emtr is not None:
                ax.plot(etla_x_emtr,etla_emtr,'r')
            print('Median:',med)
            if plot_mean:
                plt.axvline(x = ka,ls = lstyle,color = axvcolor)
            #plt.xlim(0,100)
            if text_in_title and not noshow:
                plt.title(f'{foretitle} mean {ka:.2f} median {med:.2f}')
        else:
            plt.title(f'{foretitle}')
        ax.set_xlim(0,100)
        prop = np.sum(w[nc>80])/max(1e-9,np.sum(w))*100
        print(f'{foretitle} loukussa (80 %) {prop}')        

        if not noshow:
            if figname is not None:
                plt.savefig(figname+'emtr.pdf', format = 'pdf')
            plt.show()

    def plot_emtr_fig6(self,figname = None,ax1=None,ax2=None):
        '''
        modified emtr for fig6
        '''
        axvcolor = 'gray'
        lstyle = '--'
        maxt = self.map_age(64)
        #emtr_tilat = set([0,1,4,7,8,9,10,13]) # include 14?
        emtr_tilat = set(self.episodestats.emtr_states())
        paino = self.episodestats.get_pop_weights()[1:maxt,:].ravel() # ryhmäpainot
        
        etla_x_ptr,etla_ptr,etla_x_emtr,etla_emtr = self.empstats.get_emtr()

        #alivemask = (self.episodestats.popempstate== self.env.get_mortstate()) # pois kuolleet
        
        alivemask = np.zeros_like(self.episodestats.infostats_pop_emtr)
        for t in range(alivemask.shape[0]):
            for k in range(alivemask.shape[1]):
                if self.episodestats.popempstate[t,k] in emtr_tilat:
                    alivemask[t,k] = False
                else:
                    alivemask[t,k] = True

        # emtr
        emtr = ma.ravel(ma.array(self.episodestats.infostats_pop_emtr[1:maxt,:],mask = alivemask[1:maxt,:]))
        self.plot_density(emtr,etla_x_emtr = etla_x_emtr,etla_emtr = etla_emtr,text_in_title=False,plot_mean=False,bins=51,ax=ax1,paino = paino)

        # ptr
        tvax = ma.ravel(ma.array(self.episodestats.infostats_pop_tva[1:maxt,:],mask = alivemask[1:maxt,:]))
        self.plot_density(tvax,etla_x_emtr = etla_x_ptr,etla_emtr = etla_ptr,xlabel = 'PTR',text_in_title=False,plot_mean=False,bins=51,ax=ax2,paino = paino)

    def plot_emtr(self,figname = None):
        axvcolor = 'gray'
        lstyle = '--'
        maxt = self.map_age(64)
        #emtr_tilat = set([0,1,4,7,8,9,10,13]) # include 14?
        emtr_tilat = set(self.episodestats.emtr_states())
        paino = self.episodestats.get_pop_weights()[1:maxt,:].ravel() # ryhmäpainot
        
        etla_x_ptr,etla_ptr,etla_x_emtr,etla_emtr = self.empstats.get_emtr()

        print_html('<h2>EMTR</h2>')

        #alivemask = (self.episodestats.popempstate== self.env.get_mortstate()) # pois kuolleet
        
        alivemask = np.zeros_like(self.episodestats.infostats_pop_emtr)
        for t in range(alivemask.shape[0]):
            for k in range(alivemask.shape[1]):
                if self.episodestats.popempstate[t,k] in emtr_tilat:
                    alivemask[t,k] = False
                else:
                    alivemask[t,k] = True

        #alivemask = (self.episodestats.popempstate not in emtr_tilat) # pois kuolleet
        emtr = ma.ravel(ma.array(self.episodestats.infostats_pop_emtr[1:maxt,:],mask = alivemask[1:maxt,:]))
        self.plot_density(emtr,figname = figname,etla_x_emtr = etla_x_emtr,etla_emtr = etla_emtr,paino = paino)

        #fig,ax = plt.subplots()
        #ax.set_xlabel('EMTR')
        #ax.set_ylabel('Density')
        #ax.hist(emtr,density = True,bins = 100)
        #ax.hist(nc,density = True,bins = bins2)
        ##ax.plot(etla_x_emtr,etla_emtr,'r')
        #plt.xlim(0,100)
        #plt.show()

        for k in emtr_tilat:
            mask = self.episodestats.get_empstatemask(k) #(self.episodestats.popempstate != k) 
            emtr = ma.ravel(ma.array(self.episodestats.infostats_pop_emtr[1:maxt,:],mask = mask[1:maxt,:]))
            self.plot_density(emtr,figname = figname,etla_x_emtr = etla_x_emtr,etla_emtr = etla_emtr,foretitle = f'state {k}',paino = paino)

        print_html('<h2>PTR</h2>')

        tvax = ma.ravel(ma.array(self.episodestats.infostats_pop_tva[1:maxt,:],mask = alivemask[1:maxt,:]))
        self.plot_density(tvax,figname = figname,etla_x_emtr = etla_x_ptr,etla_emtr = etla_ptr,foretitle = f'kaikki',xlabel = 'PTR',paino = paino)

        for k in emtr_tilat:
            #mask = (self.episodestats.popempstate != k) 
            mask = self.episodestats.get_empstatemask(k)
            tvax = ma.ravel(ma.array(self.episodestats.infostats_pop_tva[1:maxt,:],mask = mask[1:maxt,:]))
            self.plot_density(tvax,figname = figname,etla_x_emtr = etla_x_ptr,etla_emtr = etla_ptr,foretitle = f'state {k}',xlabel = 'PTR',paino = paino)

        mask = self.episodestats.get_empstatemask(10)*self.episodestats.get_empstatemask(1)
        #mask = (self.episodestats.popempstate != 10)*(self.episodestats.popempstate != 1)
        #mask1 = (self.episodestats.popempstate != 1)
        #mask = ma.mask_or(mask10,mask1) # miehet pois        
        tvax = ma.ravel(ma.array(self.episodestats.infostats_pop_tva[1:maxt,:],mask = mask[1:maxt,:]))
        self.plot_density(tvax,figname = figname,etla_x_emtr = etla_x_ptr,etla_emtr = etla_ptr,foretitle = f'työssä (1,10)',xlabel = 'PTR',paino = paino)
        nc,w = self.emtr_havainnot(tvax,paino)
        prop = np.sum(w[nc>80])/max(1e-9,np.sum(w))*100
        print(f'työssä: työttömyysloukussa (80 %) {prop}')

        for k in emtr_tilat:
            #mask = (self.episodestats.popempstate != k) 
            mask = self.episodestats.get_empstatemask(k)
            tvax = ma.ravel(ma.array(self.episodestats.infostats_pop_tva[1:maxt,:],mask = mask[1:maxt,:]))
            nc,w = self.emtr_havainnot(tvax,paino)
            prop = np.sum(w[nc>80])/max(1e-9,np.sum(w))*100
            print(f'{k}: työttömyysloukussa (80 %) {prop}')

#         for k in emtr_tilat:
#             mask = (self.episodestats.popempstate != k) 
#             tvax = ma.ravel(ma.array(self.episodestats.infostats_pop_emtr[1:maxt,:],mask = mask[1:maxt,:]))
#             nc = ma.masked_where(np.isnan(tvax), tvax).compressed()
#             mask2 = nc >= 1
#             prop = np.count_nonzero(nc<1)/max(1,nc.shape[0])*100
#             print(f'{k}: (1 %) {prop}')
# 
#         for k in emtr_tilat:
#             mask = ma.make_mask(self.episodestats.popempstate != k) 
#             tvax = ma.array(self.episodestats.infostats_pop_emtr[1:maxt,:],mask = mask[1:maxt,:])
#             nc = ma.masked_where(np.isnan(tvax), tvax)
#             mask2 = ma.mask_or(mask[1:maxt,:],nc >= 10)
#             w = ma.array(self.episodestats.infostats_pop_wage[1:maxt,:],mask = mask2).compressed()
#             pw = ma.array(self.episodestats.infostats_pop_potential_wage[1:maxt,:],mask = mask2).compressed()
#             em = ma.array(self.episodestats.infostats_pop_emtr[1:maxt,:],mask = mask2).compressed()
#             netto = ma.array(self.episodestats.infostats_poptulot_netto[1:maxt,:],mask = mask2).compressed()
#             for s,v in enumerate(em):
#                 print(f'{k}:',w[s],pw[s],v,netto[s])

                    
    ## FROM simstats.py

    def test_emtr(self):
        maxt = self.map_age(64)
        emtr_tilat = set(self.episodestats.emtr_states(laaja = False))
    
        for k in emtr_tilat:
            #mask = (self.episodestats.popempstate != k) 
            mask = self.episodestats.get_empstatemask(k)
            tvax = ma.array(self.episodestats.infostats_pop_emtr[1:maxt,:],mask = mask[1:maxt,:])
            mask2 = tvax >= 1
            w = ma.array(self.episodestats.infostats_pop_wage[1:maxt,:],mask = tvax)
            print('w',w)

    def plot_aggkannusteet(self,ben,loadfile,baseloadfile = None,figname = None,label = None,baselabel = None):
        '''
        FIXME
        '''
        f = h5py.File(loadfile, 'r')
        netto = f['netto'][()]
        eff = f['eff'][()]
        tva = f['tva'][()]
        osa_tva = f['osa_tva'][()]
        min_salary = f['min_salary'][()]
        max_salary = f['max_salary'][()]
        step_salary = f['step_salary'][()]
        n = f['n'][()]
        f.close()
        
        basic_marg = fin_benefits.Marginals(ben,year = self.year)

        if baseloadfile is not None:
            f = h5py.File(baseloadfile, 'r')
            basenetto = f['netto'][()]
            baseeff = f['eff'][()]
            basetva = f['tva'][()]
            baseosatva = f['osa_tva'][()]
            f.close()        
            
            basic_marg.plot_insentives(netto,eff,tva,osa_tva,min_salary = min_salary,max_salary = max_salary+step_salary,figname = figname,
                step_salary = step_salary,basenetto = basenetto,baseeff = baseeff,basetva = basetva,baseosatva = baseosatva,
                otsikko = label,otsikkobase = baselabel)
        else:
            basic_marg.plot_insentives(netto,eff,tva,osa_tva,min_salary = min_salary,max_salary = max_salary+step_salary,figname = figname,
                step_salary = step_salary,otsikko = label,otsikkobase = baselabel)
                    
               
    # def compare_epistats(self,filename1,cc2,label1 = 'perus',label2 = 'vaihtoehto',figname = None,greyscale = True):
    #     m_best1,m_median1,s_emp1,median_htv1,u_tmtuki1,u_ansiosid1,h_median1,mn_median1 = self.get_simstats(filename1)
    #     _,m_mean1,s_emp1,mean_htv1,u_tmtuki1,u_ansiosid1,h_mean1,mn_mean1 = self.get_simstats(filename1,use_mean = True)

    #     tyoll_osuus2,htv_osuus2,tyot_osuus2,kokotyo_osuus2,osatyo_osuus2 = self.episodestats.comp_employed_ratio(cc2.empstate)
    #     htv2,tyoll2,haj2,tyollaste2,tyolliset2,osatyolliset2,kokotyolliset2,osata2,kokota2 = \
    #         self.episodestats.comp_tyollisyys_stats(cc2.empstate,scale_time = True,start = s,end = e) # /cc2.n_pop
    #     ansiosid_osuus2,tm_osuus2 = self.episodestats.comp_employed_detailed(cc2.empstate)
        
    #     m_best2 = tyoll_osuus2
    #     m_median2 = tyoll_osuus2
    #     s_emp2 = s_emp1*0
    #     median_htv2 = htv_osuus2
    #     #u_tmtuki2,
    #     #u_ansiosid2,
    #     #h_median2,
    #     mn_median2 = tyoll_osuus2
    #     m_mean2 = tyoll_osuus2
    #     s_emp2 = 0*s_emp1
    #     mean_htv2 = htv_osuus2
    #     #u_tmtuki2,
    #     #u_ansiosid2,
    #     #h_mean2,
    #     #mn_mean2

    #     if greyscale:
    #         plt.style.use('grayscale')
    #         plt.rcParams['figure.facecolor'] = 'white' # Or any suitable colour...
        
    #     print('Vaikutus mediaanityöllisyyteen {:.0f} htv ({:.0f} vs {:.0f})'.format(median_htv2-median_htv1,median_htv2,median_htv1))
    #     print('Vaikutus keskiarvotyöllisyyteen {:.0f} htv ({:.0f} vs {:.0f})'.format(mean_htv2-mean_htv1,mean_htv2,mean_htv1))

    #     fig,ax = plt.subplots()
    #     ax.set_xlabel(self.labels['age'])
    #     ax.set_ylabel('Employment rate [%]')
    #     x = np.linspace(self.min_age,self.max_age,self.n_time)
    #     ax.plot(x[1:],100*m_mean2[1:],label = label2)
    #     ax.plot(x[1:],100*m_mean1[1:],ls = '--',label = label1)
    #     ax.set_ylim([0,100])  
    #     ax.legend()
    #     if figname is not None:
    #         plt.savefig(figname+'tyollisyys.pdf')        
    #     plt.show()

    #     fig,ax = plt.subplots()
    #     ax.set_xlabel(self.labels['age'])
    #     ax.set_ylabel('Työllisyysero [hlö/htv]')
    #     x = np.linspace(self.min_age,self.max_age,self.n_time)
    #     ax.plot(x[1:],mn_median2[1:]-mn_median1[1:],label = label2+' miinus '+label1)
    #     ax.plot(x[1:],h_median2[1:]-h_median1[1:],label = label2+' miinus '+label1+' htv')
    #     ax.legend()
    #     plt.show()

    #     fig,ax = plt.subplots()
    #     ax.set_xlabel(self.labels['age'])
    #     ax.set_ylabel(self.labels['tyottomien osuus'])
    #     x = np.linspace(self.min_age,self.max_age,self.n_time)
    #     ax.plot(x[1:],100*u_tmtuki1[1:],ls = '--',label = 'tm-tuki, '+label1)
    #     ax.plot(x[1:],100*u_tmtuki2[1:],label = 'tm-tuki, '+label2)
    #     ax.plot(x[1:],100*u_ansiosid1[1:],ls = '--',label = 'ansiosidonnainen, '+label1)
    #     ax.plot(x[1:],100*u_ansiosid2[1:],label = 'ansiosidonnainen, '+label2)
    #     ax.legend()
    #     if figname is not None:
    #         plt.savefig(figname+'tyottomyydet.pdf')        
    #     plt.show()

    #     fig,ax = plt.subplots()
    #     ax.set_xlabel(self.labels['age'])
    #     ax.set_ylabel(self.labels['tyottomien osuus'])
    #     x = np.linspace(self.min_age,self.max_age,self.n_time)
    #     ax.plot(x[1:],100*(m_median2[1:]-m_median1[1:]),label = label1)
    #     plt.show()

    def plot_compare_csvirta(self,m1,m2,lbl):
        nc1 = np.reshape(np.cumsum(m1),m1.shape)
        nc2 = np.reshape(np.cumsum(m2),m1.shape)
        fig,ax = plt.subplots()
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        plt.plot(x,nc1)
        plt.plot(x,nc2)
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel(lbl)
        plt.show()
        fig,ax = plt.subplots()
        plt.plot(x,nc1-nc2)
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel('diff '+lbl)
        plt.show()

    def plot_compare_virtadistribs(self,tyoll_virta1,tyoll_virta2,tyot_virta1,tyot_virta2,tyot_virta_ansiosid1,tyot_virta_ansiosid2,tyot_virta_tm1,tyot_virta_tm2,label1 = '',label2 = ''):
        m1 = np.mean(tyoll_virta1,axis = 0,keepdims = True).transpose()
        m2 = np.mean(tyoll_virta2,axis = 0,keepdims = True).transpose()
        fig,ax = plt.subplots()
        plt.plot(m1,label = label1)
        plt.plot(m2,label = label2)
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel('Keskimääräinen työllisyysvirta')
        plt.show()
        self.plot_compare_virrat(m1,m2,virta_label = 'työllisyys',label1 = label1,label2 = label2,ymin = 0,ymax = 5000)
        self.plot_compare_csvirta(m1,m2,'cumsum työllisyysvirta')

        m1 = np.mean(tyot_virta1,axis = 0,keepdims = True).transpose()
        m2 = np.mean(tyot_virta2,axis = 0,keepdims = True).transpose()
        self.plot_compare_virrat(m1,m2,virta_label = 'työttömyys',label1 = label1,label2 = label2)
        self.plot_compare_csvirta(m1,m2,'cumsum työttömyysvirta')

        m1 = np.mean(tyot_virta_ansiosid1,axis = 0,keepdims = True).transpose()
        m2 = np.mean(tyot_virta_ansiosid2,axis = 0,keepdims = True).transpose()
        self.plot_compare_virrat(m1,m2,virta_label = 'ei-tm-työttömyys',label1 = label1,label2 = label2)
        m1 = np.mean(tyot_virta_tm1,axis = 0,keepdims = True).transpose()
        m2 = np.mean(tyot_virta_tm2,axis = 0,keepdims = True).transpose()
        self.plot_compare_virrat(m1,m2,virta_label = 'tm-työttömyys',label1 = label1,label2 = label2)
        n1 = (np.mean(tyoll_virta1,axis = 0,keepdims = True)-np.mean(tyot_virta1,axis = 0,keepdims = True)).transpose()
        n2 = (np.mean(tyoll_virta2,axis = 0,keepdims = True)-np.mean(tyot_virta2,axis = 0,keepdims = True)).transpose()
        self.plot_compare_virrat(n1,n2,virta_label = 'netto',label1 = label1,label2 = label2,ymin = -1000,ymax = 1000)
        self.plot_compare_csvirta(n1,n2,'cumsum nettovirta')

    def plot_unemp_durdistribs(self,kestot,kestot2 = None):
        if len(kestot.shape)>2:
            m1 = self.episodestats.empdur_to_dict(np.mean(kestot,axis = 0))
        else:
            m1 = self.episodestats.empdur_to_dict(kestot)

        if len(kestot.shape)>2:
            m1 = self.episodestats.empdur_to_dict(np.mean(kestot,axis = 0))
        else:
            m1 = self.episodestats.empdur_to_dict(kestot)


        df = pd.DataFrame.from_dict(m1,orient = 'index',columns = ['0-6 m','6-12 m','12-18 m','18-24 m','yli 24 m'])
        print(tabulate(df, headers = 'keys', tablefmt = 'psql', floatfmt = ",.2f"))

    def plot_compare_unemp_durdistribs(self,kestot1,kestot2,viimekesto1,viimekesto2,label1 = '',label2 = ''):
        print('Keskikestot käytettyjen ansiosidonnaisten päivärahojen mukaan')
        print(label1)
        self.plot_unemp_durdistribs(kestot1)
        print(label2)
        self.plot_unemp_durdistribs(kestot2)

        print('Keskikestot viimeisimmän työttömyysjakson mukaan')
        print(label1)
        self.plot_unemp_durdistribs(viimekesto1)
        print(label2)
        self.plot_unemp_durdistribs(viimekesto2)
                            
    def fit_norm(self,diff):
        diff_stdval = np.std(diff)
        diff_meanval = np.mean(diff)
        diff_minval = np.min(diff)
        diff_maxval = np.max(diff)
        sz = (diff_maxval-diff_minval)/10
        x = np.linspace(diff_minval,diff_maxval,1000)
        y = norm.pdf(x,diff_meanval,diff_stdval)*diff.shape[0]*sz
    
        return x,y

    def plot_simstat_unemp_all(self,ratio,unempratio = False,figname = None,grayscale = False,tyovoimatutkimus = False,fig=None,ax=None):
        '''
        Plottaa työttömyysaste (unempratio = True) tai työttömien osuus väestöstö (False)
        '''
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        if unempratio:
            unempratio_stat_tvt = 100*self.empstats.unempratio_stats(g = 0,tyossakayntitutkimus = False)
            unempratio_stat_tkt = 100*self.empstats.unempratio_stats(g = 0,tyossakayntitutkimus = True)
        else:
            unempratio_stat_tvt = 100*self.empstats.unemp_stats(g = 0,tyossakayntitutkimus = False)
            unempratio_stat_tkt = 100*self.empstats.unemp_stats(g = 0,tyossakayntitutkimus = True)

        if self.language== 'Finnish':
            labeli = 'keskimääräinen työttömien osuus väestöstö '            
            labeli2 = 'työttömien osuus väestöstö'
        else:
            labeli = 'proportion of unemployed'            
            labeli2 = 'Unemployment rate'

        if unempratio:
            ylabeli = self.labels['Työttömyysaste [%]']
        else:
            ylabeli = self.labels['Työttömien osuus [%]']

        if fig is None:
            fig,ax = plt.subplots()

        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel(ylabeli)
        ax.plot(x,ratio,label = self.labels['malli'])
        if tyovoimatutkimus:
            ax.plot(x,unempratio_stat_tvt,ls = '--',label = self.labels['havainto']+',työvoimatutkimus')
            ax.plot(x,unempratio_stat_tkt,ls = '--',label = self.labels['havainto']+',työssäkäyntitutkimus')
        else:
            ax.plot(x,unempratio_stat_tkt,ls = '--',label = self.labels['havainto'])
        ax.legend(frameon=False)
        if figname is not None:
            plt.savefig(figname+'tyottomyysaste.'+self.figformat, format = self.figformat)
        if fig is None:
            plt.show() 
    
    def sel_subset(self,df,subset):
        if subset==0:
            list_ben=['tyottomyyspvraha','ansiopvraha','peruspvraha','asumistuki',
                      'tyoelakemeno','kansanelakemeno','takuuelakemeno','elatustuki','lapsilisa','opintotuki',
                      'isyyspaivaraha','aitiyspaivaraha','kotihoidontuki','sairauspaivaraha','toimeentulotuki','etuusmeno']
        elif subset==1:
            list_ben=['tyotulosumma','etuusmeno','nettotulot','valtionvero','kunnallisvero','ylevero','alv',
                      'ptel','tyottomyysvakuutusmaksu','tyoelakemaksu','sairausvakuutusmaksu','pvhoitomaksu','ta_maksut',
                      'julkinen talous, netto']
        elif subset==2:
            list_ben=['tyotulosumma','nettotulot','tyotulosumma osa-aika','tyotulosumma kokoaika',
                      'valtionvero','kunnallisvero','alv','ylevero',
                      'ptel','tyottomyysvakuutusmaksu','tyoelakemaksu','sairausvakuutusmaksu','pvhoitomaksu','ta_maksut',
                      'verotettava etuusmeno','julkinen talous, netto']
        elif subset==3:
            list_ben=['työssä 63+','työssä ja eläkkeellä','työllisiä 18-62','työllisiä','osaaikatyössä','kokoaikatyössä'] # 'ovella'
        elif subset==4:
            list_ben=['yhteensä','työllisiä','osaaikatyössä','kokoaikatyössä','työssä 63+','työssä ja eläkkeellä','työikäisiä 18-62',
                      'aikuisia','lapsia','pareja','yksinhuoltajia','lapsiperheitä'] # 'ovella'
        elif subset==5:
            list_ben=['tyotulosumma','tyotulosumma osa-aika','tyotulosumma kokoaika','etuusmeno','verot+maksut+alv','nettotulot']
        elif subset==6:
            list_ben=['työssä 63+','työssä ja eläkkeellä','työllisiä 18-62','työllisiä','osaaikatyössä','kokoaikatyössä','työkyvyttömyyseläkkeellä']
        elif subset==7:
            list_ben=['tyotulosumma','tyotulosumma eielakkeella','tyotulosumma, eläkkeellä','tyotulosumma osa-aika','tyotulosumma kokoaika','etuusmeno','valtionvero','kunnallisvero','alv',
                      'ptel','tyottomyysvakuutusmaksu','tyoelakemaksu','sairausvakuutusmaksu','verot+maksut+alv+ta','julkinen talous, netto']
        elif subset==8:
            list_ben=['tyottomyyspvraha','asumistuki','sairauspaivaraha','toimeentulotuki','tyokyvyttomyyselakemeno','vanhuuselakemeno','osittainenvanhuuselakemeno',
                      'tyoelakemeno','kansanelakemeno','takuuelakemeno','etuusmeno']

        list_ben_eng=[self.output_labels[x] for x in list_ben]
        df2 = df.loc[list_ben_eng]
        df2 = df2.style.format(decimal='.', thousands=',', precision=0)

        return df2

    def plot_restables(self,filename,grayscale = False,figname = None,cc2 = None, title='baseline'):
        '''
        tuota tuloksia IME LCM-paperia varten
        '''
        q = self.episodestats.comp_participants(scale = True)
        q_stat = self.empstats.stat_participants(lkm = False)
        q_days = self.empstats.stat_days()
        df1 = pd.DataFrame.from_dict(q,orient = 'index',columns = ['estimate (py)'])
        df2 = pd.DataFrame.from_dict(q_stat,orient = 'index',columns = ['toteuma'])
        df3 = pd.DataFrame.from_dict(q_days,orient = 'index',columns = ['htv_tot'])

        df = df1.copy()
        df[self.output_labels['toteuma (#)']] = df2['toteuma']
        df[self.output_labels['toteuma (py)']] = df3['htv_tot']
        df[self.output_labels['diff (py)']] = df['estimate (py)']-df[self.output_labels['toteuma (py)']]
        print(self.sel_subset(df,6).to_latex())

        if grayscale:
            plt.style.use('grayscale')
            plt.rcParams['figure.facecolor'] = 'white' # Or any suitable colour...
        
        q_stat = self.empstats.stat_participants(lkm = False)
        q_days = self.empstats.stat_days()
        df3 = pd.DataFrame.from_dict(q_days,orient = 'index',columns = ['htv_tot'])
        df_htv = htv_budget.copy()
        df_htv[self.output_labels['toteuma (htv)']] = df3['htv_tot']
        df_htv[self.output_labels['diff (htv)']] = df_htv['htv']-df_htv[self.output_labels['toteuma (htv)']]

        df_lkm = participants.copy()
        df2 = pd.DataFrame.from_dict(q_stat,orient = 'index',columns = ['toteuma'])
        df_lkm[self.output_labels['toteuma (#)']] = df2['toteuma']
        df_lkm[self.output_labels['diff (#)']] = df_lkm['lkm']-df_lkm[self.output_labels['toteuma (#)']]

        q_stat = self.empstats.stat_budget()
        cctext = 'budget'
        df4 = budget.copy() # pd.DataFrame.from_dict(budget,orient = 'index',columns = ['e/y'])
        #df4.loc[:,'e/v'] /= 1_000_000
        df5 = pd.DataFrame.from_dict(q_stat,orient = 'index',columns = [cctext])
        #df5.loc[:,'e/v'] /= 1_000_000

        df_budget = self.compare_df(df4,df5,cctext1 = 'e/v',cctext2 = cctext,cctext2_new = cctext)
        
        print(self.sel_subset(df_budget,0).to_latex())
        print(self.sel_subset(df_budget,2).to_latex())
        print(self.sel_subset(df_budget,1).to_latex())
        print(self.sel_subset(df_budget,5).to_latex())
        print(self.sel_subset(df_lkm,4).to_latex())
        print(self.sel_subset(df_htv,3).to_latex())
        print(df_budget)

    def compare_restables(self,filename,filename2,figname=None,label1='rev',label2='baseline',grayscale=False):                
        if grayscale:
            plt.style.use('grayscale')
            plt.rcParams['figure.facecolor'] = 'white' # Or any suitable colour...
        
            q = self.episodestats.comp_budget(scale = True)
            if cc is None:
                q_stat = self.empstats.stat_budget()
            else:
                q_stat = cc.episodestats.comp_budget(scale = True)

            df1 = pd.DataFrame.from_dict(q,orient = 'index',columns = ['me/y'])
            df1.loc[:,'me/y'] = df1.loc[:,'me/y'] / 1_000_000
            df2 = pd.DataFrame.from_dict(q_stat,orient = 'index',columns = [cctext])
            df2.loc[:,cctext] = df2.loc[:,cctext] / 1_000_000
            df = self.compare_df(df1,df2,cctext1 = selftext+'me/y',cctext2 = cctext,cctext2_new = cctext)

            print('Rahavirrat skaalattuna väestötasolle')
            print(self.sel_subset(df,5).to_latex())
            #print(tabulate(df, headers = 'keys', tablefmt = 'psql', floatfmt = ",.0f"))

            q = self.episodestats.comp_participants(scale = True,lkm = False)
            q_lkm = self.episodestats.comp_participants(scale = True,lkm = True)

            if cc is None:
                q_stat = self.empstats.stat_participants(scale = True,lkm = True)
                q_days = self.empstats.stat_days()
            else:
                q_stat = cc.episodestats.comp_participants(scale = True,lkm = True)
                q_days = cc.episodestats.comp_participants(scale = True,lkm = False)

            df1 = pd.DataFrame.from_dict(q,orient = 'index',columns = ['estimate (py)'])
            df2 = pd.DataFrame.from_dict(q_days,orient = 'index',columns = [cctext+' (py)'])
            df4 = pd.DataFrame.from_dict(q_lkm,orient = 'index',columns = ['estimate (#)'])
            df5 = pd.DataFrame.from_dict(q_stat,orient = 'index',columns = [cctext+' (#)'])

            df = df1.copy()
            df[cctext+' (py)'] = df2[cctext+' (py)']
            df['diff (py)'] = df['estimate (py)']-df[cctext+' (py)']

            print('Henkilövuosia töissä väestötasolla')
            print(self.sel_subset(df,5).to_latex())
            #print(tabulate(df, headers = 'keys', tablefmt = 'psql', floatfmt = ",.0f"))

            df = df4.copy()
            df[cctext+' (#)'] = df5[cctext+' (#)']
            df['diff (#)'] = df['estimate (#)']-df[cctext+' (#)']
            print('Henkilöiden lkm tiloissa väestötasolla')
            print(self.sel_subset(df,6).to_latex())
            #print(tabulate(df, headers = 'keys', tablefmt = 'psql', floatfmt = ",.0f"))

    def plot_simstats(self,filename,grayscale = False,figname = None,cc2 = None):
        agg_htv,agg_tyoll,agg_rew,agg_discounted_rew,emp_tyolliset,emp_tyolliset_osuus,\
            emp_tyottomat,emp_tyottomat_osuus,emp_htv,emps,best_rew,\
            best_emp,emps,agg_netincome,agg_equivalent_netincome,budget,participants,htv_budget,\
            alives,agg_empstate,agg_alives,agg_tyottomyysaste,emp_tyottomyysaste,pt_agg,pt_agegroup,\
            galives,agg_galives,gempstate,agg_gempstate\
                = self.episodestats.load_simstats(filename)

        mean_htv,mean_tyoll,h_mean,m_mean,diff_htv,mean_rew,um_mean,m_mean,std_htv,h_std,mean_unempratio \
            = self.episodestats.get_simstats(filename,use_mean = True)
        median_htv,median_tyoll,h_median,m_median,median_rew,um_median,std_tyoll,s_tyoll,median_unempratio \
            = self.episodestats.get_simstats(filename,use_mean = False)
        if self.version>0:
            print('lisäpäivillä on {:.0f} henkilöä'.format(self.episodestats.count_putki_dist(emps)))

        if grayscale:
            plt.style.use('grayscale')
            plt.rcParams['figure.facecolor'] = 'white' # Or any suitable colour...

        diff_htv = agg_htv-mean_htv
        diff_tyoll = agg_tyoll-median_tyoll
        mean_discounted_rew = np.mean(agg_discounted_rew)
        mean_netincome = np.mean(agg_netincome)
        mean_equi_netincome = np.mean(agg_equivalent_netincome)

        fig,ax = plt.subplots()
        x = np.linspace(8,48,6)
        plt.bar(x,100*pt_agg[0,:],width=7)
        ax.set_xticks([8,16,24,32,40,48])
        ax.set_ylabel(self.labels['osuus %'])
        ax.set_xlabel(self.labels['Työaika [h]'])
        plt.show()

        print(f'Mean undiscounted reward {mean_rew}')
        print(f'Mean discounted reward {mean_discounted_rew}')
        print(f'Mean net income {mean_netincome} mean equivalent net income {mean_equi_netincome}')
        fig,ax = plt.subplots()
        ax.set_xlabel('Discounted rewards')
        ax.set_ylabel(self.labels['Lukumäärä'])
        ax.hist(agg_discounted_rew,color = 'lightgray')
        plt.show()
        
        x,y = self.fit_norm(diff_htv)
        
        m_median = np.median(emp_tyolliset_osuus,axis = 0)
        s_emp = np.std(emp_tyolliset_osuus,axis = 0)
        m_best = emp_tyolliset_osuus[best_emp,:]

        q_stat = self.empstats.stat_participants(lkm = False)
        q_days = self.empstats.stat_days()
        df3 = pd.DataFrame.from_dict(q_days,orient = 'index',columns = ['htv_tot'])
        df_htv = htv_budget.copy()
        df_htv[self.output_labels['toteuma (htv)']] = df3['htv_tot']
        df_htv[self.output_labels['diff (htv)']] = df_htv['htv']-df_htv[self.output_labels['toteuma (htv)']]

        df_lkm = participants.copy()
        df2 = pd.DataFrame.from_dict(q_stat,orient = 'index',columns = ['toteuma'])
        df_lkm[self.output_labels['toteuma (#)']] = df2['toteuma']
        df_lkm[self.output_labels['diff (#)']] = df_lkm['lkm']-df_lkm[self.output_labels['toteuma (#)']]

        q_stat = self.empstats.stat_budget()
        cctext = 'budget'
        df4 = budget.copy() # pd.DataFrame.from_dict(budget,orient = 'index',columns = ['e/y'])
        df5 = pd.DataFrame.from_dict(q_stat,orient = 'index',columns = [cctext])
        df_budget = self.compare_df(df4,df5,cctext1 = 'e/v',cctext2 = cctext,cctext2_new = cctext)

        print(tabulate(df_budget, headers = 'keys', tablefmt = 'psql', floatfmt = ",.0f"))
        print(tabulate(df_lkm, headers = 'keys', tablefmt = 'psql', floatfmt = ",.0f"))
        print('Henkilövuosia tiloissa skaalattuna väestötasolle henkilövuosina')
        #print(tabulate(htv_budget, headers = 'keys', tablefmt = 'psql', floatfmt = ",.0f"))
        print(tabulate(df_htv, headers = 'keys', tablefmt = 'psql', floatfmt = ",.0f"))

        if self.minimal:
            print('Työllisyyden keskiarvo {:.0f} htv mediaani {:.0f} htv std {:.0f} htv'.format(mean_htv,median_htv,std_htv))
        else:
            print('Työllisyyden keskiarvo keskiarvo {:.0f} htv, mediaani {:.0f} htv std {:.0f} htv\n'
                  'keskiarvo {:.0f} työllistä, mediaani {:.0f} työllistä, std {:.0f} työllistä'.format(
                    mean_htv,median_htv,std_htv,mean_tyoll,median_tyoll,std_tyoll))

        fig,ax = plt.subplots()
        ax.set_xlabel(self.labels['Poikkeama työllisyydessä [htv]'])
        ax.set_ylabel(self.labels['Lukumäärä'])
        ax.hist(diff_htv,color = 'lightgray')
        ax.plot(x,y,color = 'black')
        if figname is not None:
            plt.savefig(figname+'poikkeama.pdf')
        plt.show()

        fig,ax = plt.subplots()
        ax.set_xlabel(self.labels['Osatyön osuus %'])
        ax.set_ylabel(self.labels['age'])
        ax.hist(diff_htv,color = 'lightgray')
        ax.plot(x,y,color = 'black')
        plt.legend(frameon=False)
        if figname is not None:
            plt.savefig(figname+'pt_age.pdf')
        plt.show()

        fig,ax = plt.subplots()
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        labeli2 = 'proportion working parttime, '
        for gender in range(2):
            if gender== 0:
                leg = self.labels['Miehet']
                g = 'men'
                pstyle = '-'
            else:
                g = 'women'
                leg = self.labels['Naiset']
                pstyle = ''

            tyollisyysaste,osatyoaste,tyottomyysaste,ka_tyottomyysaste = \
                self.episodestats.comp_empratios_gender(gempstate=agg_gempstate,galive=agg_galives,gender = g,unempratio = False)

            ax.plot(x,osatyoaste,'{}'.format(pstyle),label = 'LCM {}'.format(leg))

        o_x,m_osatyo,f_osatyo = self.empstats.stats_parttimework()
        if grayscale:
            ax.plot(o_x,f_osatyo,ls = '--',label = self.labels['havainto, naiset'])
            ax.plot(o_x,m_osatyo,ls = '--',label = self.labels['havainto, miehet'])
        else:
            ax.plot(o_x,f_osatyo,label = self.labels['havainto, naiset'])
            ax.plot(o_x,m_osatyo,label = self.labels['havainto, miehet'])
        labeli = 'osatyöaste '#+str(ka_tyottomyysaste)
        ylabeli = 'Osatyön osuus työnteosta [%]'
        ax.legend(frameon=False)
        ax.set_ylabel(self.labels['Osatyön osuus %'])
        ax.set_xlabel(self.labels['age'])
        if figname is not None:
            plt.savefig(figname+'pt_estimate.pdf')
        plt.show()


        fig,ax = plt.subplots()
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel(self.labels['Työllisyysaste [%]'])
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        ax.plot(x,100*np.transpose(emp_tyolliset_osuus),linewidth = 0.4)
        ax.plot(x,100*m_mean,label = 'keskiarvo')
        ax.legend(frameon=False)
        if figname is not None:
            plt.savefig(figname+'tyollisyyshajonta.pdf')
        plt.show()

        if self.version>0:
            x,y = self.fit_norm(diff_tyoll)
            fig,ax = plt.subplots()
            ax.set_xlabel(self.labels['Poikkeama työllisyydessä [henkilöä]'])
            ax.set_ylabel(self.labels['Lukumäärä'])
            ax.hist(diff_tyoll,color = 'lightgray')
            ax.plot(x,y,color = 'black')
            plt.show()

        fig,ax = plt.subplots()
        ax.set_xlabel(self.labels['Palkkio'])
        ax.set_ylabel(self.labels['Lukumäärä'])
        ax.hist(agg_rew)
        plt.show()

        fig,ax = plt.subplots()
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel(self.labels['Työllisyysaste [%]'])
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        ax.plot(x,100*m_mean,label = 'keskiarvo')
        ax.plot(x,100*m_median,label = 'mediaani')
        ax.plot(x,100*m_best,label = 'paras')
        ax.plot(x,100*self.empstats.emp_stats(),label = 'havainto')
        ax.legend()
        plt.show()

        self.plot_various_groups(empstate=agg_empstate,alive=agg_alives,figname = 'agg_empstate')
        self.plot_emp_vs_workforce(empstate=agg_empstate,alive=agg_alives,figname = 'agg_workforce')
        self.plot_simstat_unemp_all(100*um_mean,unempratio = False)
        self.plot_simstat_unemp_all(100*mean_unempratio,unempratio = True)

        if False:
            fig,ax = plt.subplots()
            ax.set_xlabel(self.labels['age'])
            ax.set_ylabel(self.labels['Hajonta työllisyysasteessa [%]'])
            x = np.linspace(self.min_age,self.max_age,self.n_time)
            ax.plot(x,100*std_tyoll)
            plt.show()

        unemp_distrib1,emp_distrib1,unemp_distrib_bu1,\
            tyoll_distrib1,tyoll_distrib_bu1,\
            tyoll_virta,tyot_virta,tyot_virta_ansiosid,tyot_virta_tm,\
            unemp_dur,unemp_lastdur,unemp_basis_distrib = self.episodestats.load_simdistribs(filename)
       
        print('Keskikestot käytettyjen ansiosidonnaisten päivärahojen mukaan')
        self.plot_unemp_durdistribs(unemp_dur)
        print('Keskikestot viimeisimmän työttömyysjakson mukaan')
        self.plot_unemp_durdistribs(unemp_lastdur)

        #self.plot_compare_empdistribs(emp_distrib1,emp_distrib2,label = 'vaihtoehto')
        self.plot_unempdistribs(unemp_distrib1,figname = figname,max = 2.5,miny = 1e-5,maxy = 1)
        #self.plot_tyolldistribs(unemp_distrib1,tyoll_distrib1,tyollistyneet = True,figname = figname)
        self.plot_tyolldistribs_both(unemp_distrib1,tyoll_distrib1,max = 2.5,figname = figname)


    def plot_simfig_no8(self,filename,grayscale = True,figname = None,cc2 = None):
        '''
        Create fig no 7 to the paper
        '''

        # create benefits
        if grayscale:
            plt.style.use('grayscale')
            plt.rcParams['figure.facecolor'] = 'white' # Or any suitable colour...

        fig,ax = plt.subplots(2,1)

        self.plot_simfig_unempbasis(filename,fig=fig,ax=ax[0])

        # create emtr and ptr
        agg_htv,agg_tyoll,agg_rew,agg_discounted_rew,emp_tyolliset,emp_tyolliset_osuus,\
            emp_tyottomat,emp_tyottomat_osuus,emp_htv,emps,best_rew,best_emp,emps,\
            agg_netincome,agg_equivalent_netincome,budget,participants,htv_budget,alives,agg_empstate,agg_alives,\
            agg_tyottomyysaste,emp_tyottomyysaste,pt_agg,pt_agegroup,galives,agg_galives,gempstate,agg_gempstate = \
            self.episodestats.load_simstats(filename)

        fig.subplots_adjust(hspace=0.3)
        self.plot_unemp_shares(ax=ax[1],empstate=agg_empstate,alive=agg_alives,legend_infig=True)
        add_label(ax)

        if figname is not None:
            plt.savefig(figname+'fig8.pdf')

    def plot_simfig_no2(self,grayscale = False,figname = None):
        '''
        Create fig no 2 to the paper
        '''

        if grayscale:
            plt.style.use('grayscale')
            plt.rcParams['figure.facecolor'] = 'white' # Or any suitable colour...

        fig,ax = plt.subplots(1,2)

        empstate_ratio = 100*self.episodestats.empstate/self.episodestats.alive
        ratio_label = self.labels['osuus']
        self.plot_states(empstate_ratio,ylabel = ratio_label,stack = True,ax=ax[0],legend_infig=False)

        self.plot_emp_vs_workforce(empstate=None,alive=None,figname = None,ax = ax[1],legend_infig=True)
        fig.subplots_adjust(wspace=0.9)
        add_label(ax)
        if figname is not None:
                plt.savefig(figname, format = 'pdf')
        plt.show()

    def plot_simfig_no6(self,grayscale = False,figname = None):
        '''
        Create fig no 2 to the paper
        '''

        if grayscale:
            plt.style.use('grayscale')
            plt.rcParams['figure.facecolor'] = 'white' # Or any suitable colour...

        fig,ax = plt.subplots(1,2)

        empstate_ratio = 100*self.episodestats.empstate/self.episodestats.alive
        ratio_label = self.labels['osuus']
        self.plot_states(empstate_ratio,ylabel = ratio_label,stack = True,ax=ax[0],legend_infig=False)

        self.plot_emp_vs_workforce(empstate=None,alive=None,figname = None,ax = ax[1],legend_infig=True)
        fig.subplots_adjust(wspace=0.9)
        add_label(ax)
        if figname is not None:
                plt.savefig(figname, format = 'pdf')
        plt.show()        

    def plot_simfig_no5(self,filename,grayscale = False,figname = None,cc2 = None):
        '''
        Create fig no 5 to the paper
        '''
        agg_htv,agg_tyoll,agg_rew,agg_discounted_rew,emp_tyolliset,emp_tyolliset_osuus,\
            emp_tyottomat,emp_tyottomat_osuus,emp_htv,emps,best_rew,\
            best_emp,emps,agg_netincome,agg_equivalent_netincome,budget,participants,htv_budget,\
            alives,agg_empstate,agg_alives,agg_tyottomyysaste,emp_tyottomyysaste,pt_agg,pt_agegroup,\
            galives,agg_galives,gempstate,agg_gempstate\
                = self.episodestats.load_simstats(filename)

        mean_htv,mean_tyoll,h_mean,m_mean,diff_htv,mean_rew,um_mean,m_mean,std_htv,h_std,mean_unempratio \
            = self.episodestats.get_simstats(filename,use_mean = True)
        median_htv,median_tyoll,h_median,m_median,median_rew,um_median,std_tyoll,s_tyoll,median_unempratio \
            = self.episodestats.get_simstats(filename,use_mean = False)
        if self.version>0:
            print('lisäpäivillä on {:.0f} henkilöä'.format(self.episodestats.count_putki_dist(emps)))

        if grayscale:
            plt.style.use('grayscale')
            plt.rcParams['figure.facecolor'] = 'white' # Or any suitable colour...

        diff_htv = agg_htv-mean_htv
        diff_tyoll = agg_tyoll-mean_tyoll
        mean_discounted_rew = np.mean(agg_discounted_rew)
        mean_netincome = np.mean(agg_netincome)
        mean_equi_netincome = np.mean(agg_equivalent_netincome)

        harju_x = np.array([10,20,30,40,50])
        harju_y = np.array([0.011825,0.027524,0.072397,0.860807,0.027448])

        fig,ax = plt.subplots(2,2)
        #fig.tight_layout()
        x = np.linspace(8,48,6)
        ax[0,0].bar(x,100*pt_agg[0,:]/np.sum(pt_agg[0,:]),width=7)
        #ax[0,0].bar(harju_x,100*harju_y,width=7)
        ax[0,0].set_xticks([8,16,24,32,40,48])
        ax[0,0].set_ylabel(self.labels['osuus %'])
        ax[0,0].set_xlabel(self.labels['Työaika [h]'])
        
        m_median = np.median(emp_tyolliset_osuus,axis = 0)
        s_emp = np.std(emp_tyolliset_osuus,axis = 0)
        m_best = emp_tyolliset_osuus[best_emp,:]

        if True:
            q_stat = self.empstats.stat_participants(lkm = False)
            q_days = self.empstats.stat_days()
            df3 = pd.DataFrame.from_dict(q_days,orient = 'index',columns = ['htv_tot'])
            df_htv = htv_budget.copy()
            df_htv[self.output_labels['toteuma (htv)']] = df3['htv_tot']
            df_htv[self.output_labels['diff (htv)']] = df_htv['htv']-df_htv[self.output_labels['toteuma (htv)']]

            df_lkm = participants.copy()
            df2 = pd.DataFrame.from_dict(q_stat,orient = 'index',columns = ['toteuma'])
            df_lkm[self.output_labels['toteuma (#)']] = df2['toteuma']
            df_lkm[self.output_labels['diff (#)']] = df_lkm['lkm']-df_lkm[self.output_labels['toteuma (#)']]

            q_stat = self.empstats.stat_budget()
            cctext = 'budget'
            df4 = budget.copy() # pd.DataFrame.from_dict(budget,orient = 'index',columns = ['e/y'])
            df5 = pd.DataFrame.from_dict(q_stat,orient = 'index',columns = [cctext])
            df_budget = self.compare_df(df4,df5,cctext1 = 'e/v',cctext2 = cctext,cctext2_new = cctext)

        x = np.linspace(self.min_age,self.max_age,self.n_time)
        labeli2 = 'proportion working parttime, '
        for gender in range(2):
            if gender== 0:
                leg = self.labels['Miehet']
                g = 'men'
                pstyle = '-'
            else:
                g = 'women'
                leg = self.labels['Naiset']
                pstyle = ''

            tyollisyysaste,osatyoaste,tyottomyysaste,ka_tyottomyysaste = \
                self.episodestats.comp_empratios_gender(gempstate=agg_gempstate,galive=agg_galives,gender = g,unempratio = False)

            ax[0,1].plot(x,osatyoaste,'{}'.format(pstyle),label = 'LCM {}'.format(leg))

        o_x,m_osatyo,f_osatyo = self.empstats.stats_parttimework()
        if grayscale:
            ax[0,1].plot(o_x,f_osatyo,ls = '--',label = self.labels['havainto, naiset'])
            ax[0,1].plot(o_x,m_osatyo,ls = '--',label = self.labels['havainto, miehet'])
        else:
            ax[0,1].plot(o_x,f_osatyo,label = self.labels['havainto, naiset'])
            ax[0,1].plot(o_x,m_osatyo,label = self.labels['havainto, miehet'])
        labeli = 'osatyöaste '#+str(ka_tyottomyysaste)
        ylabeli = 'Osatyön osuus työnteosta [%]'
        ax[0,1].legend(frameon=False)
        ax[0,1].set_ylabel(self.labels['Osatyön osuus %'])
        ax[0,1].set_xlabel(self.labels['age'])

        unemp_distrib1,emp_distrib1,unemp_distrib_bu1,\
            tyoll_distrib1,tyoll_distrib_bu1,\
            tyoll_virta,tyot_virta,tyot_virta_ansiosid,tyot_virta_tm,\
            unemp_dur,unemp_lastdur,unemp_basis_distrib = self.episodestats.load_simdistribs(filename)

        self.plot_simstat_unemp_all(100*mean_unempratio,unempratio = True,fig=fig,ax=ax[1,0])
        self.plot_tyolldistribs_both(unemp_distrib1,tyoll_distrib1,max = 2.5,figname = figname,fig=fig,ax=ax[1,1],kuva1=False,kuva2=False,kuva3=False,kuva4=True,kyyra=True,
                                     label1='Employed',label2='Moved away')
       
        add_label(ax)
        if figname is not None:
            plt.savefig(figname+'fig5.pdf')

        #print('Keskikestot käytettyjen ansiosidonnaisten päivärahojen mukaan')
        #self.plot_unemp_durdistribs(unemp_dur)
        #print('Keskikestot viimeisimmän työttömyysjakson mukaan')
        #self.plot_unemp_durdistribs(unemp_lastdur)

        #self.plot_compare_empdistribs(emp_distrib1,emp_distrib2,label = 'vaihtoehto')
        #self.plot_unempdistribs(unemp_distrib1,figname = figname,max = 2.5,miny = 1e-5,maxy = 1)
        #self.plot_tyolldistribs(unemp_distrib1,tyoll_distrib1,tyollistyneet = True,figname = figname)
        #self.plot_tyolldistribs_both(unemp_distrib1,tyoll_distrib1,max = 2.5,figname = figname)


    def plot_simfig_no7(self,filename,filename2,label1='Reform',label2='Baseline',figname='images/comparison_',grayscale = False,cc2 = None):
        '''
        Create fig no 7 to the paper
        '''
        mean_htv1,mean_tyoll1,h_mean1,m_mean1,diff_htv1,mean_rew1,um_mean1,mean_tyolliset_osuus1,std_htv,h_std,mean_unempratio1 \
            = self.episodestats.get_simstats(filename,use_mean = True)
        median_htv1,median_tyoll1,h_median1,m_median1,median_rew1,median_tyott1,std_tyoll1,s_tyoll1,median_unempratio1 \
            = self.episodestats.get_simstats(filename,use_mean = False)
        
        mean_htv2,mean_tyoll2,h_mean2,m_mean2,diff_htv2,mean_rew2,um_mean2,mean_tyolliset_osuus1,std_htv2,s_htv1,mean_unempratio2 \
            = self.episodestats.get_simstats(filename2,use_mean = True)
        median_htv2,median_tyoll2,h_median2,m_median2,median_rew2,median_tyott2,std_tyoll2,s_tyoll2,median_unempratio2 \
            = self.episodestats.get_simstats(filename2,use_mean = False)

        agg_htv1,agg_tyoll1,agg_rew1,agg_discounted_rew1,emp_tyolliset1,emp_tyolliset_osuus1,\
            emp_tyottomat1,emp_tyottomat_osuus1,emp_htv1,emps1,best_rew1,\
            best_emp1,emps1,agg_netincome1,agg_equivalent_netincome1,budget1,participants1,htv_budget1,\
            alives1,agg_empstate1,agg_alives1,agg_tyottomyysaste1,emp_tyottomyysaste1,pt_agg1,pt_agegroup1,\
            galives1,agg_galives1,gempstate1,agg_gempstate1\
                = self.episodestats.load_simstats(filename)

        agg_htv2,agg_tyoll2,agg_rew2,agg_discounted_rew2,emp_tyolliset2,emp_tyolliset_osuus2,\
            emp_tyottomat2,emp_tyottomat_osuus2,emp_htv2,emps2,best_rew2,\
            best_emp2,emps2,agg_netincome2,agg_equivalent_netincome2,budget2,participants2,htv_budget2,\
            alives2,agg_empstate2,agg_alives2,agg_tyottomyysaste2,emp_tyottomyysaste2,pt_agg2,pt_agegroup2,\
            galives2,agg_galives2,gempstate2,agg_gempstate2\
                = self.episodestats.load_simstats(filename2)
                
        color_reform = 'black'
        color_baseline = 'darkgray'
        color_obs = 'lightgray'

        if grayscale:
            plt.style.use('grayscale')
            plt.rcParams['figure.facecolor'] = 'white' # Or any suitable colour...

        fig,ax = plt.subplots(2,2)
        ax[0,0].set_xlabel(self.labels['age'])
        ax[0,0].set_ylabel(self.labels['Työllisyysaste [%]'])
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        ax[0,0].plot(x,100*m_mean1,label = label1,color=color_reform)
        ax[0,0].plot(x,100*m_mean2,label = label2,color=color_baseline)
        ax[0,0].plot(x,100*self.empstats.emp_stats(),'--',label = 'observation',color=color_obs)
        ax[0,0].legend(frameon=False)

        ax[0,1].set_xlabel(self.labels['age'])
        ax[0,1].set_ylabel(self.labels['Työttömyysaste [%]'])
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        ax[0,1].plot(x,100*mean_unempratio1,label = label1, color=color_reform)
        ax[0,1].plot(x,100*mean_unempratio2,label = label2, color=color_baseline)
        ax[0,1].plot(x,100*self.empstats.unempratio_stats(tyossakayntitutkimus=True),'--',label = 'Observation',color=color_obs)
        ax[0,1].legend(frameon=False)

        x = np.linspace(8,48,6)
        wd=3
        ax[1,0].bar(x-wd,pt_agg1[0,:]*mean_tyoll1,width=3,label = label1, color=color_reform)
        ax[1,0].bar(x,pt_agg2[0,:]*mean_tyoll2,width=3,label = label2, color=color_baseline)
        ax[1,0].set_xticks([8,16,24,32,40,48])
        ax[1,0].legend(frameon=False)
        ax[1,0].set_ylabel(self.labels['lkm'])
        ax[1,0].set_xlabel(self.labels['Työaika [h]'])
        
        unemp_distrib1,emp_distrib1,unemp_distrib_bu1,\
            tyoll_distrib1,tyoll_distrib_bu1,\
            tyoll_virta1,tyot_virta1,tyot_virta_ansiosid1,tyot_virta_tm1,\
            unemp_dur1,unemp_lastdur1,unemp_basis_distrib1 = self.episodestats.load_simdistribs(filename)

        unemp_distrib2,emp_distrib2,unemp_distrib_bu2,\
            tyoll_distrib2,tyoll_distrib_bu2,\
            tyoll_virta2,tyot_virta2,tyot_virta_ansiosid2,tyot_virta_tm2,\
            unemp_dur2,unemp_lastdur2,unemp_basis_distrib2 = self.episodestats.load_simdistribs(filename2)

        #print('Keskikestot käytettyjen ansiosidonnaisten päivärahojen mukaan')
        #self.plot_compare_unemp_durdistribs(unemp_dur1,unemp_dur2,unemp_lastdur1,unemp_lastdur2,label1 = label1,label2 = label2)

        #self.plot_compare_empdistribs(emp_distrib1,emp_distrib2,label1 = label1,label2 = label2)
        #self.plot_unempdistribs(unemp_distrib1,figname = figname,max = 4,miny = 1e-3,maxy = 2,unemp_distrib2 = unemp_distrib2,label1 = label1,label2 = label2,fig=fig,ax=ax[1,1])
        self.plot_tyolldistribs_both(unemp_distrib1,tyoll_distrib1,max = 2.5,figname = figname,emp_distrib2 = unemp_distrib2,tyoll_distrib2 = tyoll_distrib2,
                                     label1 = label1,label2 = label2,fig=fig,ax=ax[1,1],kuva1=False,kuva2=False,kuva3=True,kuva4=False)
        add_label(ax)

        if figname is not None:
            plt.savefig(figname+'fig7.pdf')

    def plot_simfig_unempbasis(self,filename,grayscale = False,figname = None,ax = None,fig = None):
        '''
        Compare unemp basis against observation
        '''

        if grayscale:
            plt.style.use('grayscale')
            plt.rcParams['figure.facecolor'] = 'white' # Or any suitable colour...

        unemp_distrib1,emp_distrib1,unemp_distrib_bu1,\
            tyoll_distrib1,tyoll_distrib_bu1,\
            tyoll_virta,tyot_virta,tyot_virta_ansiosid,tyot_virta_tm,\
            unemp_dur,unemp_lastdur,unemp_basis_distrib = self.episodestats.load_simdistribs(filename)

        nofig = False
        if fig is None:
            nofig = True
            fig,ax = plt.subplots(1,1)

        self.plot_unempbasis_distrib(unemp_basis_distrib,figname = None,ax=ax,fig=fig) # ax = ax[1],
        fig.subplots_adjust(wspace=0.9)
        #add_label(ax)

        if nofig:
            if figname is not None:
                    plt.savefig(figname, format = 'pdf')
                    
            plt.show()

    def plot_simstat_workforce_stack(self,empstate,figname = None):
        empstate_ratio = 100*self.episodestats.empstate/self.episodestats.alive
        ratio_label = self.labels['osuus']
        if figname is not None:
            self.plot_states(empstate_ratio,ylabel = ratio_label,stack = True,figname = figname+'_stack')
        else:
            self.plot_states(empstate_ratio,ylabel = ratio_label,stack = True)

    
    def compare_simtables(self,filename,filename2,figname=None,label1='rev',label2='baseline',grayscale=False):
        mean_htv1,mean_tyoll1,h_mean1,m_mean1,diff_htv1,mean_rew1,um_mean1,mean_tyolliset_osuus1,std_htv,h_std,mean_unempratio1 \
            = self.episodestats.get_simstats(filename,use_mean = True)
        median_htv1,median_tyoll1,h_median1,m_median1,median_rew1,median_tyott1,std_tyoll1,s_tyoll1,mean_unempratio1 \
            = self.episodestats.get_simstats(filename,use_mean = False)
        
        mean_htv2,mean_tyoll2,h_mean2,m_mean2,diff_htv2,mean_rew2,um_mean2,mean_tyolliset_osuus1,std_htv2,s_htv1,mean_unempratio2 \
            = self.episodestats.get_simstats(filename2,use_mean = True)
        median_htv2,median_tyoll2,h_median2,m_median2,median_rew2,median_tyott2,std_tyoll2,s_tyoll2,median_unempratio \
            = self.episodestats.get_simstats(filename2,use_mean = False)

        agg_htv1,agg_tyoll1,agg_rew1,agg_discounted_rew1,emp_tyolliset1,emp_tyolliset_osuus1,\
            emp_tyottomat1,emp_tyottomat_osuus1,emp_htv1,emps1,best_rew1,\
            best_emp1,emps1,agg_netincome1,agg_equivalent_netincome1,budget1,participants1,htv_budget1,\
            alives1,agg_empstate1,agg_alives1,agg_tyottomyysaste1,emp_tyottomyysaste1,pt_agg1,pt_age1,\
            galives1,agg_galives1,gempstate1,agg_gempstate1\
                = self.episodestats.load_simstats(filename)

        agg_htv2,agg_tyoll2,agg_rew2,agg_discounted_rew2,emp_tyolliset2,emp_tyolliset_osuus2,\
            emp_tyottomat2,emp_tyottomat_osuus2,emp_htv2,emps2,best_rew2,\
            best_emp2,emps2,agg_netincome2,agg_equivalent_netincome2,budget2,participants2,htv_budget2,\
            alives2,agg_empstate2,agg_alives2,agg_tyottomyysaste2,emp_tyottomyysaste2,pt_agg2,pt_age2,\
            galives2,agg_galives2,gempstate2,agg_gempstate2\
                = self.episodestats.load_simstats(filename2)
                
        if self.version>0:
            print('{}: lisäpäivillä on {:.0f} henkilöä'.format(label1,self.episodestats.count_putki_dist(emps1)))
            print('{}: lisäpäivillä on {:.0f} henkilöä'.format(label2,self.episodestats.count_putki_dist(emps2)))

        if grayscale:
            plt.style.use('grayscale')
            plt.rcParams['figure.facecolor'] = 'white' # Or any suitable colour...

        mean_discounted_rew1 = np.mean(agg_discounted_rew1)
        mean_netincome1 = np.mean(agg_netincome1)
        mean_equi_netincome1 = np.mean(agg_equivalent_netincome1)

        mean_discounted_rew2 = np.mean(agg_discounted_rew2)
        mean_netincome2 = np.mean(agg_netincome2)
        mean_equi_netincome2 = np.mean(agg_equivalent_netincome2)        

        print('Vaikutus mediaanityöllisyyteen {:.0f} htv ({:.0f} vs {:.0f})'.format(median_htv2-median_htv1,median_htv2,median_htv1))
        print('Vaikutus keskiarvotyöllisyyteen {:.0f} htv ({:.0f} vs {:.0f})'.format(mean_htv2-mean_htv1,mean_htv2,mean_htv1))

        print(f'Mean undiscounted reward {mean_rew1} ({label1}) vs {mean_rew2} ({label2})')
        #print(f'Mean discounted reward {mean_discounted_rew1} v2 {mean_discounted_rew2}')
        print(f'Mean net income {mean_netincome1} mean equivalent net income {mean_equi_netincome2}')
        
        dif_budget = self.compare_df(budget1,budget2,cctext1 = 'e/v',cctext2 = 'e/v',cctext1_new = label1+' e/v',cctext2_new = label2+' e/v')
        dif_participants = self.compare_df(participants1,participants2,cctext1 = 'lkm',cctext2 = 'lkm',cctext1_new = label1+' (#)',cctext2_new = label2+' (#)')
        dif_htv_budget = self.compare_df(htv_budget1,htv_budget2,cctext1 = 'htv',cctext2 = 'htv',cctext2_new = label2+' (py)')

        print(self.sel_subset(dif_budget,0).to_latex())
        print(self.sel_subset(dif_budget,1).to_latex())
        print(self.sel_subset(dif_budget,2).to_latex())
        print(self.sel_subset(dif_budget,5).to_latex())
        print(self.sel_subset(dif_participants,4).to_latex())
        print(self.sel_subset(dif_htv_budget,3).to_latex())

        if self.minimal:
            print('Työllisyyden keskiarvo {:.0f} htv mediaani {:.0f} htv std {:.0f} htv'.format(mean_htv1,median_htv1,std_htv1))
        else:
            print(f'{label1:s} Työllisyyden keskiarvo keskiarvo {mean_htv1:.0f} htv, mediaani {median_htv1:.0f} htv, std {mean_tyoll1:.0f} htv\n'
                  f'keskiarvo {mean_tyoll1:.0f} työllistä, mediaani {median_tyoll1:.0f} työllistä, std {std_tyoll1:.0f} työllistä')
            print(f'{label2:s} Työllisyyden keskiarvo keskiarvo {mean_htv2:.0f} htv, mediaani {median_htv2:.0f} htv, std {mean_tyoll2:.0f} htv\n'
                  f'keskiarvo {mean_tyoll2:.0f} työllistä, mediaani {median_tyoll2:.0f} työllistä, std {std_tyoll2:.0f} työllistä')

    def compare_simstats(self,filename,filename2,figname=None,label1='rev',label2='baseline',grayscale=False):
        mean_htv1,mean_tyoll1,h_mean1,m_mean1,diff_htv1,mean_rew1,um_mean1,mean_tyolliset_osuus1,std_htv1,h_std,mean_unempratio1 \
            = self.episodestats.get_simstats(filename,use_mean = True)
        median_htv1,median_tyoll1,h_median1,m_median1,median_rew1,median_tyott1,std_tyoll1,s_tyoll1,median_unempratio1 \
            = self.episodestats.get_simstats(filename,use_mean = False)
        
        mean_htv2,mean_tyoll2,h_mean2,m_mean2,diff_htv2,mean_rew2,um_mean2,mean_tyolliset_osuus1,std_htv2,s_htv1,mean_unempratio2 \
            = self.episodestats.get_simstats(filename2,use_mean = True)
        median_htv2,median_tyoll2,h_median2,m_median2,median_rew2,median_tyott2,std_tyoll2,s_tyoll2,median_unempratio2 \
            = self.episodestats.get_simstats(filename2,use_mean = False)

        agg_htv1,agg_tyoll1,agg_rew1,agg_discounted_rew1,emp_tyolliset1,emp_tyolliset_osuus1,\
            emp_tyottomat1,emp_tyottomat_osuus1,emp_htv1,emps1,best_rew1,\
            best_emp1,emps1,agg_netincome1,agg_equivalent_netincome1,budget1,participants1,htv_budget1,\
            alives1,agg_empstate1,agg_alives1,agg_tyottomyysaste1,emp_tyottomyysaste1,pt_agg1,pt_agegroup1,\
            galives1,agg_galives1,gempstate1,agg_gempstate1\
                = self.episodestats.load_simstats(filename)

        agg_htv2,agg_tyoll2,agg_rew2,agg_discounted_rew2,emp_tyolliset2,emp_tyolliset_osuus2,\
            emp_tyottomat2,emp_tyottomat_osuus2,emp_htv2,emps2,best_rew2,\
            best_emp2,emps2,agg_netincome2,agg_equivalent_netincome2,budget2,participants2,htv_budget2,\
            alives2,agg_empstate2,agg_alives2,agg_tyottomyysaste2,emp_tyottomyysaste2,pt_agg2,pt_agegroup2,\
            galives2,agg_galives2,gempstate2,agg_gempstate2\
                = self.episodestats.load_simstats(filename2)
                
        color_reform = 'black'
        color_baseline = 'darkgray'
        color_obs = 'lightgray'

        if self.version>0:
            print('{}: lisäpäivillä on {:.0f} henkilöä'.format(label1,self.episodestats.count_putki_dist(emps1)))
            print('{}: lisäpäivillä on {:.0f} henkilöä'.format(label2,self.episodestats.count_putki_dist(emps2)))

        if grayscale:
            plt.style.use('grayscale')
            plt.rcParams['figure.facecolor'] = 'white' # Or any suitable colour...

        mean_discounted_rew1 = np.mean(agg_discounted_rew1)
        mean_netincome1 = np.mean(agg_netincome1)
        mean_equi_netincome1 = np.mean(agg_equivalent_netincome1)

        mean_discounted_rew2 = np.mean(agg_discounted_rew2)
        mean_netincome2 = np.mean(agg_netincome2)
        mean_equi_netincome2 = np.mean(agg_equivalent_netincome2)        

        print('Vaikutus mediaanityöllisyyteen {:.0f} htv ({:.0f} vs {:.0f})'.format(median_htv1-median_htv2,median_htv1,median_htv2))
        print('Vaikutus keskiarvotyöllisyyteen {:.0f} htv ({:.0f} vs {:.0f})'.format(mean_htv1-mean_htv2,mean_htv1,mean_htv2))

        print(f'Mean undiscounted reward {mean_rew1} ({label1}) vs {mean_rew2} ({label2})')
        #print(f'Mean discounted reward {mean_discounted_rew1} v2 {mean_discounted_rew2}')
        print(f'Mean net income {mean_netincome1} mean equivalent net income {mean_equi_netincome2}')
        
        dif_budget = self.compare_df(budget1,budget2,cctext1 = 'e/v',cctext2 = 'e/v',cctext1_new = label1+' e/v',cctext2_new = label2+' e/v')
        dif_participants = self.compare_df(participants1,participants2,cctext1 = 'lkm',cctext2 = 'lkm',cctext1_new = label1+' (#)',cctext2_new = label2+' (#)')
        dif_htv_budget = self.compare_df(htv_budget1,htv_budget2,cctext1 = 'htv',cctext2 = 'htv',cctext2_new = label2+' (py)')

        print(tabulate(dif_budget, headers = 'keys', tablefmt = 'psql', floatfmt = ",.0f"))
        print(tabulate(dif_participants, headers = 'keys', tablefmt = 'psql', floatfmt = ",.0f"))
        print('Henkilövuosia tiloissa skaalattuna väestötasolle henkilövuosina')
        print(tabulate(dif_htv_budget, headers = 'keys', tablefmt = 'psql', floatfmt = ",.0f"))

        if self.minimal:
            print('Työllisyyden keskiarvo {:.0f} htv mediaani {:.0f} htv std {:.0f} htv'.format(mean_htv1,median_htv1,std_htv1))
        else:
            print(f'{label1:s} Työllisyyden keskiarvo keskiarvo {mean_htv1:.0f} htv, med. {median_htv1:.0f} htv, lkm {mean_tyoll1:.0f}, std {std_htv1:.0f} htv \n'
                  f'keskiarvo {mean_tyoll1:.0f} työllistä, mediaani {median_tyoll1:.0f} työllistä, std {std_tyoll1:.0f} työllistä')
            print(f'{label2:s} Työllisyyden keskiarvo keskiarvo {mean_htv2:.0f} htv, med. {median_htv2:.0f} htv, lkm {mean_tyoll2:.0f}, std {std_htv2:.0f} htv\n'
                  f'keskiarvo {mean_tyoll2:.0f} työllistä, mediaani {median_tyoll2:.0f} työllistä, std {std_tyoll2:.0f} työllistä')
            N1 = agg_htv1.shape[0]
            N2 = agg_htv2.shape[0]
            diff0 = np.abs(mean_htv1-mean_htv2)
            std0 = np.sqrt(std_htv1**2/N1+std_htv2**2/N2)
            t95=norm.ppf(0.95)
            t99=norm.ppf(0.99)
            t999=norm.ppf(0.999)
            conf_interval95 = t95*std0            
            conf_interval99 = t99*std0            
            conf_interval999 = t999*std0            
            signif = norm.cdf(diff0/std0)
            print(f'conf_interval at 95 % (N1: {N1}, N2: {N2}): {conf_interval95:.0f}')
            print(f'conf_interval at 99 % (N1: {N1}, N2: {N2}): {conf_interval99:.0f}')
            print(f'conf_interval at 999 % (N1: {N1}, N2: {N2}): {conf_interval999:.0f}')
            print(f'significance at {signif:.6f}')

        fig,ax = plt.subplots()
        ax.set_xlabel('Poikkeama työllisyydessä [htv]')
        ax.set_ylabel(self.labels['Lukumäärä'])
        ax.hist(diff_htv1,color = color_reform)
        ax.hist(diff_htv2,color = color_baseline)
        x1,y1 = self.fit_norm(diff_htv1)
        x2,y2 = self.fit_norm(diff_htv2)
        ax.plot(x1,y1,color = 'black')
        ax.plot(x2,y2,color = 'gray')
        if figname is not None:
            plt.savefig(figname+'poikkeama.pdf')
        plt.show()

        fig,ax = plt.subplots()
        ax.set_xlabel('Työllisyys [htv]')
        ax.set_ylabel(self.labels['Lukumäärä'])
        ax.hist(h_mean1,color = color_reform)
        ax.hist(h_mean2,color = color_baseline)
        x1,y1 = self.fit_norm(h_mean1)
        x2,y2 = self.fit_norm(h_mean2)
        ax.plot(x1,y1,color = 'black')
        ax.plot(x2,y2,color = color_baseline)
        if figname is not None:
            plt.savefig(figname+'_htv_vrt.pdf')
        plt.show()

        fig,ax = plt.subplots()
        ax.set_xlabel('Palkkio')
        ax.set_ylabel(self.labels['Lukumäärä'])
        ax.hist(agg_rew1,color = color_reform)
        ax.hist(agg_rew2,color = color_baseline)
        plt.show()
        
        #fig,ax = plt.subplots()
        #ax.set_xlabel('Discounted rewards')
        #ax.set_ylabel('Lukumäärä')
        #ax.hist(agg_discounted_rew1,color = 'lightgray')
        #ax.hist(agg_discounted_rew2,color = 'darkgray')
        #plt.show()

        fig,ax = plt.subplots()
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel(self.labels['Työllisyysaste [%]'])
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        ax.plot(x,100*m_mean1,label = label1,color=color_reform)
        #ax.plot(x,100*m_median1,label = 'mediaani '+label1)
        ax.plot(x,100*m_mean2,label = label2,color=color_baseline)
        #ax.plot(x,100*m_median2,label = 'mediaani '+label2)
        #ax.plot(x,100*(m_emp+s_emp),label = 'ka+std')
        #ax.plot(x,100*(m_emp-s_emp),label = 'ka-std')
        #ax.plot(x,100*m_best1,label = 'paras '+label1)
        #ax.plot(x,100*m_best2,label = 'paras '+label2)
        ax.plot(x,100*self.empstats.emp_stats(),'--',label = 'observation',color=color_obs)
        ax.legend(frameon=False)
        if figname is not None:
            plt.savefig(figname+'_emprate.pdf')
        plt.show()

        fig,ax = plt.subplots()
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel(self.labels['Työllisyysaste [%]'])
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        ax.plot(x,100*m_mean1-100*m_mean2,color='black')
        if figname is not None:
            plt.savefig(figname+'_empdiff.pdf')

        plt.show()

        fig,ax = plt.subplots()
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel(self.labels['Työttömyys [%]'])
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        ax.plot(x,100*um_mean1,label = label1,color=color_reform)
        ax.plot(x,100*um_mean2,label = label2,color=color_baseline)
        ax.plot(x,100*self.empstats.unemp_stats(),'--',label = 'observation',color=color_obs)
        ax.legend(frameon=False)
        if figname is not None:
            plt.savefig(figname+'_unemp.pdf')

        plt.show()

        fig,ax = plt.subplots()
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel(self.labels['Työttömyysaste [%]'])
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        ax.plot(x,100*mean_unempratio1,label = label1, color=color_reform)
        ax.plot(x,100*mean_unempratio2,label = label2, color=color_baseline)
        #ax.plot(x,100*self.empstats.unempratio_stats(),label = 'havainto')
        ax.legend()
        if figname is not None:
            plt.savefig(figname+'_unemprate.pdf')
        plt.show()

        fig,ax = plt.subplots()
        x = np.linspace(8,48,6)
        wd=3
        plt.bar(x-wd,100*pt_agg1[0,:],width=3,label = label1, color=color_reform)
        plt.bar(x,100*pt_agg2[0,:],width=3,label = label2, color=color_baseline)
        ax.set_xticks([8,16,24,32,40,48])
        ax.legend()
        ax.set_ylabel(self.labels['osuus'])
        ax.set_xlabel(self.labels['Työaika [h]'])
        if figname is not None:
            plt.savefig(figname+'_worktime_prop.pdf')
        plt.show()

        fig,ax = plt.subplots()
        x = np.linspace(8,48,6)
        wd=3
        plt.bar(x-wd,pt_agg1[0,:]*mean_tyoll1,width=3,label = label1, color=color_reform)
        plt.bar(x,pt_agg2[0,:]*mean_tyoll2,width=3,label = label2, color=color_baseline)
        ax.set_xticks([8,16,24,32,40,48])
        ax.legend()
        ax.set_ylabel(self.labels['lkm'])
        ax.set_xlabel(self.labels['Työaika [h]'])
        if figname is not None:
            plt.savefig(figname+'_worktime_abs.pdf')
        plt.show()

        fig,ax = plt.subplots()
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel('Hajonta työllisyysasteessa [%]')
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        ax.plot(x,100*s_tyoll1,label = label1,color=color_reform)
        ax.plot(x,100*s_tyoll2,label = label2,color=color_baseline)
        plt.show()

        if False:
            demog2 = self.empstats.get_demog()
            fig,ax = plt.subplots()
            ax.set_xlabel(self.labels['age'])
            ax.set_ylabel('cumsum työllisyys [lkm]')
            x = np.linspace(self.min_age,self.max_age,self.n_time)
            cs = np.cumsum(h_mean2[1:]-h_mean1[1:])
            c2 = np.cumsum(h_mean1[1:])
            c1 = np.cumsum(h_mean2[1:])
            ax.plot(x[1:],cs,label = label1)
            #emp_statsratio = 100*self.emp_stats()
            #ax.plot(x,emp_statsratio,label = 'havainto')
            #ax.legend()
            plt.show()

            for age in set([50,63,63.25,63.5]):
                mx = self.map_age(age)-1
                print('Kumulatiivinen työllisyysvaikutus {:.2f} vuotiaana {:.1f} htv ({:.0f} vs {:.0f})'.format(age,cs[mx],c1[mx],c2[mx]))
                    
        
        unemp_distrib1,emp_distrib1,unemp_distrib_bu1,\
            tyoll_distrib1,tyoll_distrib_bu1,\
            tyoll_virta1,tyot_virta1,tyot_virta_ansiosid1,tyot_virta_tm1,\
            unemp_dur1,unemp_lastdur1,unemp_basis_distrib1 = self.episodestats.load_simdistribs(filename)

        unemp_distrib2,emp_distrib2,unemp_distrib_bu2,\
            tyoll_distrib2,tyoll_distrib_bu2,\
            tyoll_virta2,tyot_virta2,tyot_virta_ansiosid2,tyot_virta_tm2,\
            unemp_dur2,unemp_lastdur2,unemp_basis_distrib2 = self.episodestats.load_simdistribs(filename2)

        #print('Keskikestot käytettyjen ansiosidonnaisten päivärahojen mukaan')
        self.plot_compare_unemp_durdistribs(unemp_dur1,unemp_dur2,unemp_lastdur1,unemp_lastdur2,label1 = label1,label2 = label2)
        #print('Keskikestot viimeisimmän työttömyysjakson mukaan')

        self.plot_compare_empdistribs(emp_distrib1,emp_distrib2,label1 = label1,label2 = label2)
        self.plot_unempdistribs(unemp_distrib1,figname = figname,max = 4,miny = 1e-3,maxy = 2,unemp_distrib2 = unemp_distrib2,label1 = label1,label2 = label2)
        #self.plot_tyolldistribs(unemp_distrib1,tyoll_distrib1,tyollistyneet = True,figname = figname)
        self.plot_tyolldistribs_both(unemp_distrib1,tyoll_distrib1,max = 4,figname = figname,emp_distrib2 = unemp_distrib2,tyoll_distrib2 = tyoll_distrib2,label1 = label1,label2 = label2)
                                                        
    def plot_ps(self,cc2,label1 = 'oma',label2 = 'baseline'):
        scalex = self.empstats.get_demog()/self.episodestats.alive #n_pop
        scalex2 = cc2.episodestats.empstats.get_demog()/cc2.episodestats.alive #n_pop

        ps1 = self.episodestats.infostats_palkkatulo * scalex
        ps2 = cc2.episodestats.infostats_palkkatulo * scalex2

        print('summa1',np.sum(ps1),'summa2',np.sum(ps2))

        fig,ax = plt.subplots()
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        ax.plot(x,ps1,label = label1)
        ax.plot(x,ps2,label = label2)
        ax.legend()
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel('palkkasummma')
        plt.show()

        cum_ps1_p2 = np.cumsum(ps1-ps2)
        fig,ax = plt.subplots()
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        ax.plot(x,cum_ps1_p2,label = label1)
        ax.legend()
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel('cumsum diff palkkasummma')
        plt.show()

        htv1 = np.sum(np.sum(self.episodestats.emp_htv,axis = 2),axis = 1) * scalex[:,0] * self.timestep
        htv2 = np.sum(np.sum(cc2.episodestats.emp_htv,axis = 2),axis = 1) * scalex2[:,0] * self.timestep

        print('htv1',np.sum(htv1),'htv2',np.sum(htv2))
        print('ps1/htv1',np.sum(ps1)/np.sum(htv1),'ps2/htv2',np.sum(ps2)/np.sum(htv2))
        print('dps/dhtv',(np.sum(ps1)-np.sum(ps2))/(np.sum(htv1)-np.sum(htv2)))
        print('dps1',np.sum(ps1)-np.sum(ps2),'hypot dps1',(np.sum(htv1)-np.sum(htv2))*np.sum(ps1)/np.sum(htv1))
        print('dps1 * veroaste',0.405*(np.sum(ps1)-np.sum(ps2)),'hypot dps1',0.405*(np.sum(htv1)-np.sum(htv2))*np.sum(ps1)/np.sum(htv1))
        print('dps/dhtv * veroaste',0.405*(np.sum(ps1)-np.sum(ps2))/(np.sum(htv1)-np.sum(htv2)),'hypot dps1',0.405*np.sum(ps1)/np.sum(htv1))

        fig,ax = plt.subplots()
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        ax.plot(x,htv1,label = label1)
        ax.plot(x,htv2,label = label2)
        ax.legend()
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel('htv')
        plt.show()

        suhde1 = ps1[:,0]/htv1
        suhde2 = ps2[:,0]/htv2

        fig,ax = plt.subplots()
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        ax.plot(x,suhde1,label = label1)
        ax.plot(x,suhde2,label = label2)
        ax.legend()
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel('ps/htv')
        plt.show()

        suhde = suhde1/suhde2

        fig,ax = plt.subplots()
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        ax.plot(x,suhde,label = 'suhteiden suhde')
        ax.legend()
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel('suhteiden suhde')
        plt.show()

        print('suhde 18-63',np.nanmean(suhde[18-18:63-18]))
        print('suhde',np.nanmean(suhde))

    def compare_with(self,cc2,label1 = 'perus',label2 = 'vaihtoehto',grayscale = True,figname = None,dash = False,palette_EK = True,to_latex=False):
        if grayscale:
            plt.style.use('grayscale')
            plt.rcParams['figure.facecolor'] = 'white' # Or any suitable colour...

        if palette_EK:
            csfont,pal = setup_EK_fonts()
        else:
            csfont = {}

        diff_emp = self.state_ratio_diff(cc2) # tiedostoissa voi olla eri määrä tilastotiloja (v12: 18-20)
        diff_emp = diff_emp*100
        x = np.linspace(self.min_age,self.max_age,self.n_time)
        real1 = self.episodestats.comp_presentvalue()
        real2 = cc2.episodestats.comp_presentvalue()
        mean_real1 = np.mean(real1,axis = 1)
        mean_real2 = np.mean(real2,axis = 1)
        initial1 = np.mean(real1[1,:])
        initial2 = np.mean(real2[1,:])

        self.compare_disab(cc = cc2, xstart = None,xend = None, label1 = label1,label2 = label2,figname=figname)

        self.plot_wage_reduction_compare(cc2,label1=label1,label2=label2)

        if self.episodestats.save_pop and cc2.episodestats.save_pop: # molemmissa henkilötason tiedot
            rew1 = self.episodestats.comp_total_reward(discounted = True)
            rew2 = cc2.episodestats.comp_total_reward(discounted = True)
            net1,eqnet1 = self.episodestats.comp_total_netincome()
            net2,eqnet2 = cc2.episodestats.comp_total_netincome()

            print(f'{label1} reward {rew1} netincome {net1:.2f} eq {eqnet1:.3f} initial {initial1}')
            print(f'{label2} reward {rew2} netincome {net2:.2f} eq {eqnet2:.3f} initial {initial2}')

        gini1 = self.episodestats.comp_gini()
        gini2 = cc2.episodestats.comp_gini()
        print(f'Gini coefficient is {label1} {gini1:.3f} vs {label2} {gini2:.3f} ')

        if self.minimal>0:
            s = 20
            e = 70
        else:
            s = 21
            e = 60 #63.5

        emp_htv1 = np.sum(self.episodestats.emp_htv,axis = 1)
        emp_htv2 = np.sum(cc2.episodestats.emp_htv,axis = 1)

        tyoll_osuus1,htv_osuus1,tyot_osuus1,kokotyo_osuus1,osatyo_osuus1 = \
            self.episodestats.comp_employed_ratio(self.episodestats.empstate,emp_htv = emp_htv1)
        tyoll_osuus2,htv_osuus2,tyot_osuus2,kokotyo_osuus2,osatyo_osuus2 = \
            cc2.episodestats.comp_employed_ratio(cc2.episodestats.empstate,emp_htv = emp_htv2)
        htv1,tyolliset1,tyottomat1,osatyolliset1,kokotyolliset1,tyollaste1,osatyolaste1,kokotyolaste1,tyottomyys_aste1 = \
            self.episodestats.comp_tyollisyys_stats(self.episodestats.empstate,scale_time = True,start = s,end = e,emp_htv = emp_htv1,agegroups = False)
        htv2,tyolliset2,tyottomat2,osatyolliset2,kokotyolliset2,tyollaste2,osatyolaste2,kokotyolaste2,tyottomyys_aste2 = \
            cc2.episodestats.comp_tyollisyys_stats(cc2.episodestats.empstate,scale_time = True,start = s,end = e,emp_htv = emp_htv2,agegroups = False)

        tyollaste1 = tyollaste1*100
        tyollaste2 = tyollaste2*100
        tyotaste1 = tyottomyys_aste1*100 # työttömät/(työlliset+työttömät) samalla ikävälillä s-e
        tyotaste2 = tyottomyys_aste2*100
        tyovoimatutk_tyollaste = self.empstats.get_tyollisyysaste_tyovoimatutkimus(self.year)
        tyovoimatutk_tytaste = self.empstats.get_tyottomyysaste_tyovoimatutkimus(self.year)
        tyossakayntitutk_tyollaste = self.empstats.get_tyollisyysaste_tyossakayntitutkimus(self.year)
        tyossakayntitutk_tytaste = self.empstats.get_tyottomyysaste_tyossakayntitutkimus(self.year)
        print('\nSic! Työllisyysaste vastaa työvoimatilaston laskutapaa!')
        print(f'Työllisyysaste1 {s}-{e}: {tyollaste1:.2f}% (työvoimatutkimus {tyovoimatutk_tyollaste:.2f}%)')
        print(f'Työllisyysaste2 {s}-{e}: {tyollaste2:.2f}% (työvoimatutkimus {tyovoimatutk_tyollaste:.2f}%)')
        print(f'Työttömyysaste1 {s}-{e}: {tyotaste1:.2f}% (työvoimatutkimus {tyovoimatutk_tytaste:.2f}%)')
        print(f'Työttömyysaste2 {s}-{e}: {tyotaste2:.2f}% (työvoimatutkimus {tyovoimatutk_tytaste:.2f}%)')

        htv1_full,tyolliset1_full,tyottomat1_full,osata1_full,kokota1_full,tyollaste1_full,osatyo_osuus1_full,kokotyo_osuus1_full,tyot_osuus1_full,tyot_aste1 = \
            self.episodestats.comp_tyollisyys_stats(self.episodestats.empstate,scale_time = True,start = 18,end = 75,emp_htv = emp_htv1,agegroups = True)
        htv2_full,tyolliset2_full,tyottomat2_full,osata2_full,kokota2_full,tyollaste2_full,osatyo_osuus2_full,kokotyo_osuus2_full,tyot_osuus2_full,tyot_aste2 = \
            cc2.episodestats.comp_tyollisyys_stats(cc2.episodestats.empstate,scale_time = True,start = 18,end = 75,emp_htv = emp_htv2,agegroups = True)
        x_full = self.min_age+np.arange(tyollaste1_full.shape[0])*self.timestep # rivit 18-75 v
        haj1 = self.episodestats.comp_uncertainty(self.episodestats.empstate,emp_htv = emp_htv1)
        haj2 = cc2.episodestats.comp_uncertainty(cc2.episodestats.empstate,emp_htv = emp_htv2)

        ansiosid_osuus1,tm_osuus1 = self.episodestats.comp_unemployed_detailed(self.episodestats.empstate)
        ansiosid_osuus2,tm_osuus2 = cc2.episodestats.comp_unemployed_detailed(cc2.episodestats.empstate)

        self.compare_against(cc = cc2,cctext = label2,selftext = label1)

        fig,ax = plt.subplots()
        ax.plot(x[1:self.n_time],mean_real1[1:self.n_time]-mean_real2[1:self.n_time],label = label1+'-'+label2)
        ax.legend()
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel('real diff')
        plt.show()

        fig,ax = plt.subplots()
        c1 = self.episodestats.comp_cumurewstate()
        c2 = cc2.episodestats.comp_cumurewstate()
        ax.plot(x,c1,label = label1)
        ax.plot(x,c2,label = label2)
        ax.legend()
        ax.set_xlabel('rev age')
        ax.set_ylabel('rew')
        plt.show()

        fig,ax = plt.subplots()
        ax.plot(x,c1-c2,label = label1+'-'+label2)
        ax.legend()
        ax.set_xlabel('rev age')
        ax.set_ylabel('rew diff')
        plt.show()

        if dash:
            ls = '--'
        else:
            ls = None

        lineplot(x_full,100*tyollaste1_full,y2 = 100*tyollaste2_full,xlim = [20,75],ylim = [0,100],label = label1,label2 = label2,xlabel = self.labels['age'],ylabel = self.labels['tyollisyysaste %'],selite = True,figname = (figname+'emp.'+self.figformat) if figname is not None else None)

        self.plot_gender_emp(cc = cc2,diff = False,label1 = label1,label2 = label2)
        self.plot_gender_emp(cc = cc2,diff = True,label1 = label1,label2 = label2)

        fig,ax = plt.subplots()
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel(self.labels['diff osuus'])
        #print(tyot_osuus1.shape,tyot_osuus2.shape,kokotyo_osuus1.shape,kokotyo_osuus2.shape,osatyo_osuus1.shape,osatyo_osuus2.shape,tyolliset1.shape,tyolliset2.shape,htv_osuus1.shape,htv_osuus2.shape)
        ax.plot(x_full,100*(tyot_osuus1_full-tyot_osuus2_full),label = 'unemployment')
        ax.plot(x_full,100*(kokotyo_osuus1_full-kokotyo_osuus2_full),label = 'fulltime work')
        if self.version in self.complex_models:
            ax.plot(x_full,100*(osatyo_osuus1_full-osatyo_osuus2_full),label = 'osa-aikatyö')
            ax.plot(x_full,100*(tyollaste1_full-tyollaste2_full),label = 'työ yhteensä')
        ax.legend()
        plt.show()

        fig,ax = plt.subplots()
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel(self.labels['diff määrissä'])
        #print(tyot_osuus1.shape,tyot_osuus2.shape,kokotyo_osuus1.shape,kokotyo_osuus2.shape,osatyo_osuus1.shape,osatyo_osuus2.shape,tyolliset1.shape,tyolliset2.shape,htv_osuus1.shape,htv_osuus2.shape)
        ax.plot(x_full,100*(tyottomat1_full-tyottomat2_full),label = 'unemployment')
        ax.plot(x_full,100*(kokota1_full-kokota2_full),label = 'fulltime work')
        if self.version in self.complex_models:
            ax.plot(x_full,100*(osata1_full-osata2_full),label = 'osa-aikatyö')
            ax.plot(x_full,100*(tyolliset1_full-tyolliset2_full),label = 'työ yhteensä')
            ax.plot(x_full,100*(htv1_full-htv2_full),label = 'htv yhteensä')
        ax.legend()
        plt.show()        

        fig,ax = plt.subplots()
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel(self.labels['tyottomyysaste'])
        ax.plot(x_full,100*tyot_osuus1_full,label = label1)
        ax.plot(x_full,100*tyot_osuus2_full,ls = ls,label = label2)
        ax.legend()
        if figname is not None:
            plt.savefig(figname+'unemp.'+self.figformat, format = self.figformat)
        plt.show()

        if self.minimal<0:
            fig,ax = plt.subplots()
            ax.set_xlabel(self.labels['age'])
            ax.set_ylabel('Kotihoidontuki [%]')
            #ax.plot(x,100*khh_osuus1,label = label1)
            #ax.plot(x,100*khh_osuus2,ls = ls,label = label2)
            ax.set_ylim([0,100])
            ax.legend()
            if figname is not None:
                plt.savefig(figname+'kht.'+self.figformat, format = self.figformat)
            plt.show()

        fig,ax = plt.subplots()
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel('Osatyö [%]')
        ax.plot(x_full,100*osatyo_osuus1_full,label = label1)
        ax.plot(x_full,100*osatyo_osuus2_full,ls = ls,label = label2)
        ax.set_ylim([0,100])
        ax.legend()
        if figname is not None:
            plt.savefig(figname+'osatyo_osuus.'+self.figformat, format = self.figformat)
        plt.show()

        fig,ax = plt.subplots()
        ax.set_xlabel(self.labels['age'])
        ax.set_ylabel(self.labels['diff osuus'])
        ax.plot(x,100*ansiosid_osuus2,ls = ls,label = 'ansiosid. työttömyys, '+label2)
        ax.plot(x,100*ansiosid_osuus1,label = 'ansiosid. työttömyys, '+label1)
        ax.plot(x,100*tm_osuus2,ls = ls,label = 'tm-tuki, '+label2)
        ax.plot(x,100*tm_osuus1,label = 'tm-tuki, '+label1)
        ax.legend()
        plt.show()

        if self.language== 'English':
            print('Influence on employment of {:.0f}-{:.0f} years old approx. {:.0f} man-years and {:.0f} employed'.format(s,e,htv1-htv2,tyolliset1-tyolliset2))
            print('- full-time {:.0f}-{:.0f} y olds {:.0f} employed ({:.0f} vs {:.0f})'.format(s,e,(kokotyolliset1-kokotyolliset2),kokotyolliset1,kokotyolliset2))
            print('- part-time {:.0f}-{:.0f} y olds {:.0f} employed ({:.0f} vs {:.0f})'.format(s,e,(osatyolliset1-osatyolliset2),osatyolliset1,osatyolliset2))
            print('Employed {:.0f} vs {:.0f} man-years'.format(htv1,htv2))
            print('Influence on employment rate for {:.0f}-{:.0f} y olds {:.2f} % ({:.2f} vs {:.2f})'.format(s,e,(tyollaste1-tyollaste2)*100,tyollaste1*100,tyollaste2*100))
            print('- full-time {:.0f}-{:.0f} y olds {:.2f} % ({:.2f} vs {:.2f})'.format(s,e,(kokota1-kokota2)*100,kokota1*100,kokota2*100))
            print('- part-time {:.0f}-{:.0f} y olds {:.2f} % ({:.2f} vs {:.2f})'.format(s,e,(osata1-osata2)*100,osata1*100,osata2*100))
        else:
            print('Työllisyysvaikutus {:.0f}-{:.0f}-vuotiaisiin noin {:.0f} htv ja {:.0f} työllistä'.format(s,e,htv1-htv2,tyolliset1-tyolliset2))
            print('- kokoaikaisiin {:.0f}-{:.0f}-vuotiailla noin {:.0f} työllistä ({:.0f} vs {:.0f})'.format(s,e,(kokotyolliset1-kokotyolliset2),kokotyolliset1,kokotyolliset2))
            print('- osa-aikaisiin {:.0f}-{:.0f}-vuotiailla noin {:.0f} työllistä ({:.0f} vs {:.0f})'.format(s,e,(osatyolliset1-osatyolliset2),osatyolliset1,osatyolliset2))
            print(f'Työllisiä {s:.0f}-{e:.0f} -vuotiaissa: {htv1:.0f} vs {htv2:.0f} htv')
            print('Työllisyysastevaikutus {:.0f}-{:.0f}-vuotiailla noin {:.2f} prosenttia ({:.2f} vs {:.2f})'.format(s,e,(tyollaste1-tyollaste2),tyollaste1,tyollaste2))
            print('- kokoaikaisiin {:.0f}-{:.0f}-vuotiailla noin {:.2f} prosenttia ({:.2f} vs {:.2f})'.format(s,e,(kokotyolaste1-kokotyolaste2)*100,kokotyolaste2*100,kokotyolaste2*100))
            print('- osa-aikaisiin {:.0f}-{:.0f}-vuotiailla noin {:.2f} prosenttia ({:.2f} vs {:.2f})'.format(s,e,(osatyolaste1-osatyolaste2)*100,osatyolaste1*100,osatyolaste2*100))

        self.episodestats.comp_employment_stats()
        cc2.episodestats.comp_employment_stats()
        if self.minimal>0:
            unemp_htv1 = np.nansum(self.episodestats.demogstates[:,0])
            unemp_htv2 = np.nansum(cc2.episodestats.demogstates[:,0])
            e_unemp_htv1 = np.nansum(self.episodestats.demogstates[:,0])
            e_unemp_htv2 = np.nansum(cc2.episodestats.demogstates[:,0])
            tm_unemp_htv1 = np.nansum(self.episodestats.demogstates[:,0])*0
            tm_unemp_htv2 = np.nansum(cc2.episodestats.demogstates[:,0])*0
            f_unemp_htv1 = np.nansum(self.episodestats.demogstates[:,0])*0
            f_unemp_htv2 = np.nansum(cc2.episodestats.demogstates[:,0])*0
        else:
            unemp_htv1 = np.nansum(self.episodestats.demogstates[:,0]+self.episodestats.demogstates[:,4]+self.episodestats.demogstates[:,13])
            unemp_htv2 = np.nansum(cc2.episodestats.demogstates[:,0]+cc2.episodestats.demogstates[:,4]+cc2.episodestats.demogstates[:,13])
            e_unemp_htv1 = np.nansum(self.episodestats.demogstates[:,0])
            e_unemp_htv2 = np.nansum(cc2.episodestats.demogstates[:,0])
            tm_unemp_htv1 = np.nansum(self.episodestats.demogstates[:,13])
            tm_unemp_htv2 = np.nansum(cc2.episodestats.demogstates[:,13])
            f_unemp_htv1 = np.nansum(self.episodestats.demogstates[:,4])
            f_unemp_htv2 = np.nansum(cc2.episodestats.demogstates[:,4])

        # epävarmuus
        delta = 1.96*1.0/np.sqrt(self.episodestats.n_pop)

        if self.language== 'English':
            print('Työttömyysvaikutus noin {:.0f} htv'.format(unemp_htv1-unemp_htv2))
            print('- ansiosidonnaiseen noin {:.0f} htv ({:.0f} vs {:.0f})'.format((e_unemp_htv1-e_unemp_htv2),e_unemp_htv1,e_unemp_htv2))
            print('- tm-tukeen {:.0f} työllistä ({:.0f} vs {:.0f})'.format((tm_unemp_htv1-tm_unemp_htv2),tm_unemp_htv1,tm_unemp_htv2))
            print('- putkeen {:.0f} työllistä ({:.0f} vs {:.0f})'.format((f_unemp_htv1-f_unemp_htv2),f_unemp_htv1,f_unemp_htv2))
            print('Uncertainty in employment rates {:.4f}, std {:.4f}'.format(delta,haj1))
        else:
            print('Työttömyysvaikutus {:.0f} htv'.format(unemp_htv1-unemp_htv2))
            print('- ansiosidonnaiseen {:.0f} htv ({:.0f} vs {:.0f})'.format((e_unemp_htv1-e_unemp_htv2),e_unemp_htv1,e_unemp_htv2))
            print('- tm-tukeen {:.0f} työllistä ({:.0f} vs {:.0f})'.format((tm_unemp_htv1-tm_unemp_htv2),tm_unemp_htv1,tm_unemp_htv2))
            print('- putkeen {:.0f} työllistä ({:.0f} vs {:.0f})'.format((f_unemp_htv1-f_unemp_htv2),f_unemp_htv1,f_unemp_htv2))
            print('epävarmuus työllisyysasteissa {:.4f}%, hajonta {:.4f}%'.format(100*delta,haj1))

        if self.episodestats.save_pop and cc2.episodestats.save_pop: # molemmissa henkilötason tiedot
            unemp_distrib,emp_distrib,unemp_distrib_bu = self.episodestats.comp_empdistribs(ansiosid = True,tmtuki = True,putki = True,outsider = False)
            tyoll_distrib,tyoll_distrib_bu = self.episodestats.comp_tyollistymisdistribs(ansiosid = True,tmtuki = True,putki = True,outsider = False)
            unemp_distrib2,emp_distrib2,unemp_distrib_bu2 = cc2.episodestats.comp_empdistribs(ansiosid = True,tmtuki = True,putki = True,outsider = False)
            tyoll_distrib2,tyoll_distrib_bu2 = cc2.episodestats.comp_tyollistymisdistribs(ansiosid = True,tmtuki = True,putki = True,outsider = False)

            self.plot_compare_empdistribs(emp_distrib,emp_distrib2,label1 = label1,label2 = label2)
            if self.language== 'English':
                print('Jakauma ansiosidonnainen+tmtuki+putki, no max age')
            else:
                print('Jakauma ansiosidonnainen+tmtuki+putki, no max age')
            self.plot_compare_unempdistribs(unemp_distrib,unemp_distrib2,label1 = label1,label2 = label2)
            self.plot_compare_unempdistribs(unemp_distrib,unemp_distrib2,label1 = label1,label2 = label2,logy = False)
            self.plot_compare_unempdistribs(unemp_distrib,unemp_distrib2,label1 = label1,label2 = label2,logy = False,diff = True)
            self.plot_compare_tyolldistribs(unemp_distrib,tyoll_distrib,unemp_distrib2,tyoll_distrib2,tyollistyneet = False,label1 = label1,label2 = label2)
            self.plot_compare_tyolldistribs(unemp_distrib,tyoll_distrib,unemp_distrib2,tyoll_distrib2,tyollistyneet = True,label1 = label1,label2 = label2)

            unemp_distrib,emp_distrib,unemp_distrib_bu = self.episodestats.comp_empdistribs(ansiosid = True,tmtuki = True,putki = True,outsider = False,max_age = 54)
            tyoll_distrib,tyoll_distrib_bu = self.episodestats.comp_tyollistymisdistribs(ansiosid = True,tmtuki = True,putki = True,outsider = False,max_age = 54)
            unemp_distrib2,emp_distrib2,unemp_distrib_bu2 = cc2.episodestats.comp_empdistribs(ansiosid = True,tmtuki = True,putki = True,outsider = False,max_age = 54)
            tyoll_distrib2,tyoll_distrib_bu2 = cc2.episodestats.comp_tyollistymisdistribs(ansiosid = True,tmtuki = True,putki = True,outsider = False,max_age = 54)

            self.plot_compare_empdistribs(emp_distrib,emp_distrib2,label1 = label1,label2 = label2)
            if self.language== 'English':
                print('Jakauma ansiosidonnainen+tmtuki+putki, max age 54')
            else:
                print('Jakauma ansiosidonnainen+tmtuki+putki, max age 54')
            self.plot_compare_unempdistribs(unemp_distrib,unemp_distrib2,label1 = label1,label2 = label2)
            self.plot_compare_tyolldistribs(unemp_distrib,tyoll_distrib,unemp_distrib2,tyoll_distrib2,tyollistyneet = False,label1 = label1,label2 = label2)
            self.plot_compare_tyolldistribs(unemp_distrib,tyoll_distrib,unemp_distrib2,tyoll_distrib2,tyollistyneet = True,label1 = label1,label2 = label2)

        if self.episodestats.save_pop and cc2.episodestats.save_pop: # molemmissa henkilötason tiedot
            print(label2)
            keskikesto = self.episodestats.comp_unemp_durations(return_q = False)
            self.plot_unemp_durdistribs(keskikesto)

            print(label1)
            keskikesto = cc2.episodestats.comp_unemp_durations(return_q = False)
            self.plot_unemp_durdistribs(keskikesto)

            tyoll_virta,tyot_virta = self.episodestats.comp_virrat(ansiosid = True,tmtuki = True,putki = True,outsider = False)
            tyoll_virta2,tyot_virta2 = cc2.episodestats.comp_virrat(ansiosid = True,tmtuki = True,putki = True,outsider = False)
            self.plot_compare_virrat(tyoll_virta,tyoll_virta2,virta_label = 'Työllisyys',label1 = label1,label2 = label2)
            self.plot_compare_virrat(tyot_virta,tyot_virta2,min_time = 40,max_time = 64,virta_label = 'Työttömyys',label1 = label1,label2 = label2)
            self.plot_compare_virrat(tyot_virta,tyot_virta2,min_time = 55,max_time = 64,virta_label = 'Työttömyys',label1 = label1,label2 = label2)

            tyoll_virta,tyot_virta = self.episodestats.comp_virrat(ansiosid = True,tmtuki = False,putki = True,outsider = False)
            tyoll_virta2,tyot_virta2 = cc2.episodestats.comp_virrat(ansiosid = True,tmtuki = False,putki = True,outsider = False)
            self.plot_compare_virrat(tyot_virta,tyot_virta2,min_time = 40,max_time = 64,virta_label = 'ei-tm-Työttömyys',label1 = label1,label2 = label2)
            self.plot_compare_virrat(tyot_virta,tyot_virta2,min_time = 55,max_time = 64,virta_label = 'ei-tm-Työttömyys',label1 = label1,label2 = label2)

            tyoll_virta,tyot_virta = self.episodestats.comp_virrat(ansiosid = False,tmtuki = True,putki = True,outsider = False)
            tyoll_virta2,tyot_virta2 = cc2.episodestats.comp_virrat(ansiosid = False,tmtuki = True,putki = True,outsider = False)
            self.plot_compare_virrat(tyot_virta,tyot_virta2,min_time = 40,max_time = 64,virta_label = 'tm-Työttömyys',label1 = label1,label2 = label2)
            self.plot_compare_virrat(tyot_virta,tyot_virta2,min_time = 55,max_time = 64,virta_label = 'tm-Työttömyys',label1 = label1,label2 = label2)


def plot_emp_years(results,years = range(2018,2026),env = 'unemployment-v12',nrows = None,ncols = 2,figsize = None,
                   figname = None,figformat = 'pdf',age_label = 'Age [y]',plot_legend = True,palette_EK = True,silent = True,
                   **lifecycle_kwargs):
    '''
    Piirtää mallin ja havaitun työllisyysasteen iän mukaan usealle vuodelle omiin paneeleihinsa.

    results: dict vuosi -> simulointitulosten tiedosto (kuten results[y] baseline-notebookissa)
    years: piirrettävät vuodet; paneelit täytetään sarakkeittain (ylhäältä alas, sitten seuraava sarake).
        Vuosia voi olla pariton määrä: ylimääräiset paneelit piilotetaan.
    nrows: rivien määrä; oletuksena niin monta kuin ncols sarakkeeseen tarvitaan (ceil(vuodet/ncols))
    figsize: kuvan koko; oletuksena (5*ncols,3*nrows)
    silent: True piilottaa Lifecycle- ja ympäristöolioiden tulostukset (parametriluettelo ym.)
    lifecycle_kwargs: Lifecycle-olion parametrit (mortality, include_ove, unemp_limit_reemp, library, ...)
    figname: jos annettu, kuva tallennetaan tiedostoon figname (+ '.'+figformat, jos tiedostopäätettä ei ole)

    Palauttaa (fig,ax).
    '''
    from .lifecycle_v3 import Lifecycle # vasta tässä: lifecycle_v3 tuo plotstats-moduulin

    years = list(years)
    if nrows is None:
        nrows = -(-len(years)//ncols) # ceil
    if figsize is None:
        figsize = (5*ncols,3*nrows)
    if len(years) > nrows*ncols:
        raise ValueError(f'plot_emp_years: {len(years)} vuotta ei mahdu {nrows}x{ncols} paneeliin')

    kwargs = dict(perustulo = False,include_putki = True,silent = silent,profile = True)
    kwargs.update(lifecycle_kwargs)

    fig,ax = plt.subplots(nrows,ncols,figsize = figsize,squeeze = False)
    for k,y in enumerate(years):
        cc = Lifecycle(env = env,year = y,**kwargs)
        cc.load_sim(results[y])
        row,col = k % nrows,k // nrows
        bottom = (row == nrows-1) or (k == len(years)-1)
        cc.plotstats.plot_emp_ax(ax[row,col],title = y,age_label = age_label if bottom else '',
                                 plot_legend = plot_legend,palette_EK = palette_EK)
    for k in range(len(years),nrows*ncols): # tyhjät paneelit pois
        ax[k % nrows,k // nrows].set_visible(False)

    fig.tight_layout()
    if figname is not None:
        if '.' not in figname.split('/')[-1]:
            figname = figname+'.'+figformat
        fig.savefig(figname,format = figformat)

    return fig,ax
