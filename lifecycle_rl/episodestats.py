'''

    episodestats.py

    implements statistic that are used in producing employment statistics for the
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
import math
import json
import functools
import ast
from tabulate import tabulate
import pandas as pd
import scipy.optimize
from tqdm import tqdm_notebook as tqdm
from . empstats import Empstats
from fin_benefits import Labels
from scipy.stats import gaussian_kde,norm
from .utils_v3 import empirical_cdf,print_html,modify_offsettext,NpEncoder,Jakauma
from datetime import datetime


#locale.setlocale(locale.LC_ALL, 'fi_FI')

def simuloiduin_painoin(func):
    '''
    Kääre funktiolle, joka tarvitsee simuloidut tiedot sellaisinaan (tallennus, intensiteettien lähtötiedot):
    ryhmäpainotus (EpisodeStats.apply_group_weights) puretaan funktion ajaksi ja palautetaan lopuksi.
    '''
    @functools.wraps(func)
    def wrapper(self,*args,**kwargs):
        painotettu = self.remove_group_weights()
        try:
            return func(self,*args,**kwargs)
        finally:
            if painotettu:
                self.apply_group_weights()
    return wrapper

class EpisodeStats():
    # True: ladatut tulokset painotetaan väestön ikä-, sukupuoli- ja koulutusrakenteeseen (apply_group_weights)
    group_scaling = True
    group_rw = None # ryhmän g suhteellinen paino aika-askeleella t (n_time,n_groups); None = ei painotusta
    _simuloidut = None # painotettujen muuttujien simuloidut arvot

    def __init__(self,timestep,n_time,n_emps,n_pop,env,minimal,min_age,max_age,min_retirementage,
                year=2018,version=9,params=None,gamma=0.92,silent=False,rapid=False,save_pop=False,
                include_perustulo=False,parttime_actions=None,lang='English'):
        self.version=version
        self.gamma=gamma
        self.params=params
        self.params['n_time'] = n_time
        self.params['n_emps'] = n_emps
        self.lab=Labels()
        self.silent=silent
        self.rapid=rapid

        self.n_emps = n_emps
        self.save_pop = save_pop
        self.include_perustulo = include_perustulo
        self.parttime_actions = parttime_actions
        self.lang = lang
        # ajon tiedot (set_run_info): RL-algoritmi, runneri ja mallitiedosto; None = ei tiedossa
        self.rl_algorithm = None
        self.rl_runner = None
        self.rl_model = None
        #self.labels = self.lab.get_labels(lang)
        self.labels = self.lab.get_output_labels(lang)

        self.complexmodels = set([4,5,6,7,8,9,10,11,12,104])
        self.undersevenmodels = set([1,2,3,4,5,6,104])
        self.minimalmodels = set([0,101])
        self.ptmodels = set([5,6,7,8,9,10,11,12])
        self.recentmodels = set([6,7,8,9,10,11,12])
        self.savings_models = set([101,102,103,104])

        if self.parttime_actions is not None:
            self.fullhtv = True
        else:
            self.fullhtv = False

        if self.version==0:
            self.add=self.add_v0
            self.n_states = 16
        elif self.version==1:
            self.add=self.add_v1
            self.n_states = 16
        elif self.version==2:
            self.add=self.add_v2
            self.n_states = 16
        elif self.version==3:
            self.add=self.add_v3
            self.n_states = 16
        elif self.version==4:
            self.add=self.add_v4
            self.n_states = 16
        elif self.version==5:
            self.add=self.add_v5
            self.n_states = 16
        elif self.version==6:
            self.add=self.add_v6
            self.n_states = 16
        elif self.version==7:
            self.n_states = 17
            self.add=self.add_v7
        elif self.version==8:
            self.n_states = 17
            self.add=self.add_v8
        elif self.version==9:
            self.n_states = 17
            self.add=self.add_v9
        elif self.version==10:
            self.n_states = 17
            self.add=self.add_v10
        elif self.version==11:
            self.n_states = 17
            self.add=self.add_v11
        elif self.version==12:
            # 20 tilastotilaa (0-19; 18 = ulkomailla, 19 = isyysvapaa ilman työsuhdetta), vanhoissa tuloksissa 18 tai 19, ks. env.get_n_states
            self.n_states = int(n_emps) if n_emps is not None and int(n_emps) >= 18 else 18
            self.add=self.add_v12
        elif self.version==101:
            self.n_states = 16
            self.add=self.add_v101
        elif self.version==104:
            self.n_states = 16
            self.add=self.add_v104
        else:
            print('Unknown version ',self.version)

        self.set_state_columns()
        self.reset(timestep,n_time,n_emps,n_pop,env,minimal,min_age,max_age,min_retirementage,year,params=params) #,lang=lang)

    def set_state_columns(self) -> None:
        '''
        Versiokohtaiset tilastosarakkeet. Kutsutaan myös load_sim:ssä, koska ladatun tiedoston versio (esim. v11,
        17 saraketta) voi poiketa ympäristön versiosta.
        '''
        # sarake 16: v7-v11 työssä oleva opiskelija (tilastoissa johdettu), v12 äitiysvapaa ilman työsuhdetta (ympäristön tila)
        self.working_student_state = 16 if self.version in {7,8,9,10,11} else None
        self.motherleave_nonwork_state = 16 if self.version==12 else None
        self.student_states = [12,16] if self.working_student_state is not None else [12]
        self.motherleave_states = [5,16] if self.motherleave_nonwork_state is not None else [5] # kaikki äitiysvapaalla olevat
        # sarake 17 (v12): sairauspäiväraha ilman työsuhdetta; tila 14 on v12:ssa sairauspäiväraha työsuhteesta
        self.sickleave_nonwork_state = 17 if self.version==12 else None
        self.sickleave_states = [14,17] if self.sickleave_nonwork_state is not None else [14] # kaikki sairauspäivärahalla olevat
        self.set_fatherleave_states()
        self.palkka_states = {1,10,16} if self.working_student_state is not None else {1,10} # palkkatyössä (ei ve+työ)


    def sum_q_to_a(self,myarray,axis=0):
        x = math.floor(round(1/0.25))
        M = myarray.shape[axis]
        L = math.floor(round(M/x)+1)
        r = np.zeros(L)
        for k in range(L):
            #print(x*k,min([M,x*k+x]))
            r[k] = np.sum(myarray[x*k:min([M,x*k+x])])
        return r

    def reset(self,timestep,n_time,n_emps,n_pop,env,minimal,min_age,max_age,min_retirementage,year,version=None,params=None,dynprog=False): # lang=None,
        self.min_age=min_age
        self.max_age=max_age
        self.min_retirementage=min_retirementage
        self.minimal=minimal

        if params is not None:
            self.params=params

        #if lang is None:
        #    self.language='English'
        #else:
        #    self.language=lang

        if version is not None:
            self.version=version

        #self.setup_labels()

        self.figformat='pdf'

        self.n_employment = n_emps
        self.n_time = n_time
        self.timestep = timestep 
        self.inv_timestep = round(1/self.timestep) 
        self.n_pop = n_pop
        self.year = year
        self.env = env
        self.reaalinen_palkkojenkasvu = 0.016
        self.palkkakerroin = (0.8*1+0.2*1.0/(1+self.reaalinen_palkkojenkasvu))**self.timestep
        self.elakeindeksi = (0.2*1+0.8*1.0/(1+self.reaalinen_palkkojenkasvu))**self.timestep
        self.dynprog = dynprog
        self.gini_coef = None

        if self.version in self.minimalmodels:
            self.n_groups = 1
        else:
            self.n_groups = 6
            
        self.empstats = Empstats(year=self.year,max_age=self.max_age,n_groups=self.n_groups,timestep=self.timestep,n_time=self.n_time,
                                min_age=self.min_age,lang=self.lang)
        self.init_variables()
        self.set_datetime()

    def init_variables(self):
        self.group_rw = None
        self._simuloidut = None
        n_emps=self.n_states
        self.empstate = np.zeros((self.n_time,n_emps),dtype = np.int64)
        self.emp_htv = np.zeros((self.n_time,self.n_groups,n_emps),dtype = float)
        self.gempstate = np.zeros((self.n_time,n_emps,self.n_groups),dtype = np.int64)
        self.deceiced = np.zeros((self.n_time,1),dtype = np.int64)
        self.alive = np.zeros((self.n_time,1),dtype = np.int64)
        self.galive = np.zeros((self.n_time,self.n_groups),dtype = np.int64)
        self.rewstate = np.zeros((self.n_time,n_emps))
        self.salaries_emp = np.zeros((self.n_time,n_emps))

        self.siirtyneet = np.zeros((self.n_time,n_emps),dtype = np.int64)
        self.siirtyneet_det = np.zeros((self.n_time,n_emps,n_emps),dtype = np.int64)
        self.pysyneet = np.zeros((self.n_time,n_emps),dtype = np.int64)
        if self.minimal:
            self.aveV = np.zeros((self.n_time,self.n_pop),dtype=float)
        self.time_in_state = np.zeros((self.n_time,n_emps))
        self.stat_tyoura = np.zeros((self.n_time,n_emps))
        self.stat_toe = np.zeros((self.n_time,n_emps))
        self.out_of_work = np.zeros((self.n_time,n_emps),dtype = np.int64)
        self.stat_wage_reduction = np.zeros((self.n_time,n_emps))
        self.stat_wage_reduction_g = np.zeros((self.n_time,n_emps,self.n_groups))
        self.infostats_taxes = np.zeros((self.n_time,1))
        self.infostats_taxes_group = np.zeros((self.n_time,self.n_groups))
        self.infostats_wagetaxes = np.zeros((self.n_time,1))
        self.infostats_wagetaxes_group = np.zeros((self.n_time,self.n_groups))
        self.infostats_taxes_distrib = np.zeros((self.n_time,n_emps))
        self.infostats_etuustulo = np.zeros((self.n_time,1))
        self.infostats_etuustulo_group = np.zeros((self.n_time,self.n_groups))
        self.infostats_perustulo = np.zeros((self.n_time,1))
        self.infostats_palkkatulo = np.zeros((self.n_time,1))
        self.infostats_palkkatulo_emp = np.zeros((self.n_time,n_emps))
        self.infostats_palkkatulo_eielakkeella = np.zeros((self.n_time,1))
        self.infostats_palkkatulo_group = np.zeros((self.n_time,self.n_groups))
        self.infostats_palkkatulo_eielakkeella_group = np.zeros((self.n_time,1))
        self.infostats_ansiopvraha = np.zeros((self.n_time,1))
        self.infostats_ansiopvraha_group = np.zeros((self.n_time,self.n_groups))
        self.infostats_tyotpvraha = np.zeros((self.n_time,1))
        self.infostats_tyotpvraha_group = np.zeros((self.n_time,self.n_groups))
        self.infostats_peruspvraha = np.zeros((self.n_time,1))
        self.infostats_peruspvraha_group = np.zeros((self.n_time,self.n_groups))
        self.infostats_asumistuki = np.zeros((self.n_time,1))
        self.infostats_asumistuki_group = np.zeros((self.n_time,self.n_groups))
        self.infostats_valtionvero = np.zeros((self.n_time,1))
        self.infostats_valtionvero_group = np.zeros((self.n_time,self.n_groups))
        self.infostats_kunnallisvero = np.zeros((self.n_time,1))
        self.infostats_kunnallisvero_group = np.zeros((self.n_time,self.n_groups))
        self.infostats_valtionvero_distrib = np.zeros((self.n_time,n_emps))
        self.infostats_kunnallisvero_distrib = np.zeros((self.n_time,n_emps))
        self.infostats_ptel = np.zeros((self.n_time,1))
        self.infostats_ptel_group = np.zeros((self.n_time,self.n_groups))
        self.infostats_tyotvakmaksu = np.zeros((self.n_time,1))
        self.infostats_tyotvakmaksu_group = np.zeros((self.n_time,self.n_groups))
        self.infostats_tyoelake = np.zeros((self.n_time,1))
        self.infostats_tyoelake_group = np.zeros((self.n_time,self.n_groups))
        self.infostats_tkelake = np.zeros((self.n_time,1))
        self.infostats_tkelake_group = np.zeros((self.n_time,self.n_groups))
        self.infostats_oveelake = np.zeros((self.n_time,1))
        self.infostats_oveelake_group = np.zeros((self.n_time,self.n_groups))
        self.infostats_veelake = np.zeros((self.n_time,1))
        self.infostats_veelake_group = np.zeros((self.n_time,self.n_groups))
        self.infostats_kansanelake = np.zeros((self.n_time,1))
        self.infostats_kansanelake_group = np.zeros((self.n_time,self.n_groups))
        self.infostats_kokoelake = np.zeros((self.n_time,1))
        self.infostats_kokoelake_group = np.zeros((self.n_time,self.n_groups))
        #self.infostats_takuuelake = np.zeros((self.n_time,1))
        self.infostats_lapsilisa = np.zeros((self.n_time,1))
        self.infostats_elatustuki = np.zeros((self.n_time,1))
        self.infostats_opintotuki = np.zeros((self.n_time,1))
        self.infostats_opintotuki_group = np.zeros((self.n_time,self.n_groups))
        self.infostats_isyyspaivaraha = np.zeros((self.n_time,1))
        self.infostats_aitiyspaivaraha = np.zeros((self.n_time,1))
        # ryhmittäin, jotta menot voidaan jakaa sukupuolittain (comp_budget gender=True)
        self.infostats_lapsilisa_group = np.zeros((self.n_time,self.n_groups))
        self.infostats_elatustuki_group = np.zeros((self.n_time,self.n_groups))
        self.infostats_isyyspaivaraha_group = np.zeros((self.n_time,self.n_groups))
        self.infostats_aitiyspaivaraha_group = np.zeros((self.n_time,self.n_groups))
        self.infostats_kotihoidontuki = np.zeros((self.n_time,1))
        self.infostats_kotihoidontuki_group = np.zeros((self.n_time,self.n_groups))
        self.infostats_sairauspaivaraha = np.zeros((self.n_time,1))
        self.infostats_sairauspaivaraha_group = np.zeros((self.n_time,self.n_groups))
        self.infostats_toimeentulotuki = np.zeros((self.n_time,1))
        self.infostats_toimeentulotuki_group = np.zeros((self.n_time,self.n_groups))
        self.infostats_tulot_netto = np.zeros((self.n_time,1))
        self.infostats_tulot_netto_group = np.zeros((self.n_time,self.n_groups))
        self.infostats_tulot_netto_emp = np.zeros((self.n_time,n_emps))
        self.infostats_pinkslip = np.zeros((self.n_time,n_emps),dtype = np.int64)
        self.infostats_tyelpremium = np.zeros((self.n_time,1),dtype=float)
        self.infostats_tyelpremium_group = np.zeros((self.n_time,self.n_groups),dtype=float)
        self.stat_paidpension = np.zeros((self.n_time,n_emps),dtype=float)
        self.stat_pension = np.zeros((self.n_time,n_emps),dtype=float)
        self.stat_unemp_after_ra = np.zeros((self.n_time,n_emps),dtype=float)
        self.poprewstate = np.zeros((self.n_time,self.n_pop),dtype=float)
        # v12: rivit ennen episodin alkua (maahanmuuttajat ennen saapumista) ovat tilassa 15, joten ne eivät näy
        # elossa olevina; kantaväestön rivit kirjoitetaan 18-vuotiaasta alkaen joka tapauksessa
        self.popempstate = np.full((self.n_time,self.n_pop),15 if self.version==12 else 0,dtype = np.int8)
        self.popstartage = np.full(self.n_pop,self.min_age,dtype = np.float32) # episodin alkuikä (maahanmuuttajilla saapumisikä)
        self.popemigrated = np.zeros(self.n_pop,dtype = np.float32) # ensimmäisen maastamuuton ikä, 0 = ei muuttanut
        self.popimmigrant = np.zeros(self.n_pop,dtype = np.int8) # 1 = ulkomaalaistaustainen henkilö
        self.stat_emigrated = np.zeros((self.n_time,1),dtype = float) # maastamuuttaneet henkilöt aika-askeleella t
        self.stat_returned = np.zeros((self.n_time,1),dtype = float) # paluumuuttaneet henkilöt aika-askeleella t
        self.stat_immigrated = np.zeros((self.n_time,1),dtype = float) # maahan saapuneet henkilöt aika-askeleella t
        self.stat_abroad = np.zeros((self.n_time,1),dtype = float) # ulkomailla asuvat (tila 18) elossa olevat henkilöt
        self.stat_tyoelake_abroad = np.zeros((self.n_time,1),dtype = float) # ulkomaille maksettu työeläke, € (kuten infostats_tyoelake)
        self.stat_taxes_abroad = np.zeros((self.n_time,1),dtype = float) # ulkomaille maksetun työeläkkeen verot, €
        self._episode_n = -1 # add_v12: viimeksi aloitettu episodi (henkilöindeksi)
        self.infostats_poptulot_netto = np.zeros((self.n_time,self.n_pop),dtype=float)

        if self.save_pop:
            self.tyoll_distrib_bu = np.zeros((self.n_time,self.n_pop),dtype=float)
            self.unemp_distrib_bu = np.zeros((self.n_time,self.n_pop),dtype=float)
            self.infostats_group = np.zeros((self.n_pop,1),dtype = np.int8)
            self.popunemprightleft = np.zeros((self.n_time,self.n_pop),dtype=float)
            self.popunemprightused = np.zeros((self.n_time,self.n_pop),dtype=float)
            self.stat_unemp_len = np.zeros((self.n_time,self.n_pop),dtype=float)
            self.infostats_pop_pinkslip = np.zeros((self.n_time,self.n_pop),dtype = np.int8)
            self.infostats_pop_wage_reduction = np.zeros((self.n_time,self.n_pop),dtype=float)
            self.infostats_pop_tyelpremium = np.zeros((self.n_time,self.n_pop),dtype=float)
            self.infostats_pop_tyoelake = np.zeros((self.n_time,self.n_pop),dtype=float)
            self.infostats_pop_kansanelake = np.zeros((self.n_time,self.n_pop),dtype=float)
            self.infostats_pop_takuuelake = np.zeros((self.n_time,self.n_pop),dtype=float)
            self.infostats_pop_paidpension = np.zeros((self.n_time,self.n_pop),dtype=float)
            self.infostats_pop_pension = np.zeros((self.n_time,self.n_pop),dtype=float)
            self.infostats_paid_tyel_pension = np.zeros((self.n_time,self.n_pop),dtype=float)
            self.infostats_pop_toe = np.zeros((self.n_time,self.n_pop),dtype=float)
            self.infostats_pop_wage = np.zeros((self.n_time,self.n_pop),dtype=float)
            self.infostats_unempwagebasis = np.zeros((self.n_time,self.n_pop),dtype=float)
            self.infostats_unempwagebasis_acc = np.zeros((self.n_time,self.n_pop),dtype=float)
            self.infostats_irr_tyel_reduced = np.zeros((self.n_pop,1),dtype=float)
            self.infostats_irr_tyel_full = np.zeros((self.n_pop,1),dtype=float)
            self.infostats_pop_emtr = np.zeros((self.n_time,self.n_pop),dtype=float)
            self.infostats_pop_tva = np.zeros((self.n_time,self.n_pop),dtype=float)
            self.infostats_pop_pt_act = np.zeros((self.n_time,self.n_pop),dtype = np.int8)
            self.infostats_pop_potential_wage = np.zeros((self.n_time,self.n_pop),dtype=float)
            self.pop_actions = np.zeros((self.n_time,self.n_pop),dtype = np.int8)
            self.infostats_pop_puoliso = np.zeros((self.n_time,self.n_pop),dtype = np.int8)
            self.pop_predrew = np.zeros((self.n_time,self.n_pop),dtype=float)
            self.infostats_pop_children_under3 = np.zeros((self.n_time,self.n_pop),dtype = np.int8)
            self.infostats_pop_children_under7 = np.zeros((self.n_time,self.n_pop),dtype = np.int8)
            self.infostats_pop_children_under18 = np.zeros((self.n_time,self.n_pop),dtype = np.int8)
            self.stat_pop_diswage5y = np.zeros((self.n_pop,1),dtype=float)
            self.infostats_npv0 = np.zeros((self.n_pop,1),dtype=float)
            self.infostats_lleft = np.zeros((self.n_time,self.n_pop),dtype=float)
            self.infostats_pop_prefnoise = np.zeros((self.n_time,self.n_pop),dtype=np.float32) # työn mieluisuus (prefnoise), v12
            self.infostats_pop_aitiyspaivaraha = np.zeros((self.n_time,self.n_pop),dtype=np.float32) # äitiysraha €/kk (ei skaalausta)
            self.infostats_pop_sairauspaivaraha = np.zeros((self.n_time,self.n_pop),dtype=np.float32) # sairauspäiväraha €/kk (ei skaalausta)

        self.infostats_pt_act = np.zeros((self.n_time,n_emps,self.n_groups,3),dtype = np.int64)
        self.infostats_puoliso = np.zeros((self.n_time,n_emps),dtype = np.int64)
        self.infostats_yksinhuoltaja = np.zeros((self.n_time,1),dtype = np.int64)
        self.infostats_lapsiperheita = np.zeros((self.n_time,1),dtype = np.int64)
        self.infostats_humancapital = np.zeros((self.n_time,1),dtype = float)
        self.infostats_sairausvakuutus = np.zeros((self.n_time,1))
        self.infostats_sairausvakuutus_group = np.zeros((self.n_time,self.n_groups))
        self.infostats_pvhoitomaksu = np.zeros((self.n_time,1),dtype=float)
        self.infostats_pvhoitomaksu_group  = np.zeros((self.n_time,self.n_groups),dtype=float)
        self.infostats_ylevero = np.zeros((self.n_time,1))
        self.infostats_ylevero_group = np.zeros((self.n_time,self.n_groups))
        self.infostats_ylevero_distrib = np.zeros((self.n_time,n_emps))
        self.infostats_children_under3 = np.zeros((self.n_time,n_emps),dtype = np.int64)
        #self.infostats_children_born = np.zeros((self.n_time,n_emps),dtype = np.int64)
        self.infostats_children_under7 = np.zeros((self.n_time,n_emps),dtype = np.int64)
        self.infostats_children_under18 = np.zeros((self.n_time,n_emps),dtype = np.int64)
        self.infostats_toe = np.zeros((self.n_time,1),dtype=float)
        self.infostats_ove = np.zeros((self.n_time,n_emps))
        self.infostats_ove_g = np.zeros((self.n_time,n_emps,self.n_groups))
        self.infostats_kassanjasen = np.zeros((self.n_time,1),dtype = np.int64)
        self.infostats_equivalent_income = np.zeros((self.n_time,1))
        self.infostats_alv = np.zeros((self.n_time,1))
        self.infostats_alv_group = np.zeros((self.n_time,self.n_groups))
        self.initial_reward=0
        self.average_discounted_reward=None
        self.average_undiscounted_reward=None
        self.rewards_computed=False
        if self.version in self.savings_models:
            self.infostats_savings = np.zeros((self.n_time,self.n_pop),dtype=float)
            self.sav_actions = np.zeros((self.n_time,self.n_pop),dtype=float)

        if not self.version in self.complexmodels:
            self.actions = np.zeros((self.n_time,n_emps),dtype = np.int64)
        else:
            self.actions = np.zeros((self.n_time,n_emps,5),dtype = np.int64)

    def add_taxes(self,t,q,newemp,n,g,person=''):
        scale=self.timestep*12
        self.infostats_taxes[t] += q[person+'verot']*scale
        self.infostats_taxes_group[t,g] += q[person+'verot']*scale
        self.infostats_wagetaxes[t] += q[person+'verot_ilman_etuuksia']*scale
        self.infostats_wagetaxes_group[t,g] += q[person+'verot_ilman_etuuksia']*scale
        self.infostats_taxes_distrib[t,newemp] += q[person+'verot']*scale
        self.infostats_etuustulo[t] += q[person+'etuustulo_brutto']*scale
        self.infostats_etuustulo_group[t,g] += q[person+'etuustulo_brutto']*scale
        self.infostats_perustulo[t] += q[person+'perustulo']*scale
        self.infostats_palkkatulo[t] += q[person+'palkkatulot']*scale
        self.infostats_palkkatulo_emp[t,newemp] += q[person+'palkkatulot']*scale
        self.infostats_palkkatulo_eielakkeella[t] += q[person+'palkkatulot_eielakkeella']*scale
        self.infostats_palkkatulo_group[t,g] += q[person+'palkkatulot']*scale
        self.infostats_ansiopvraha[t] += q[person+'ansiopvraha']*scale
        self.infostats_ansiopvraha_group[t,g] += q[person+'ansiopvraha']*scale
        self.infostats_peruspvraha[t] += q[person+'peruspvraha']*scale 
        self.infostats_peruspvraha_group[t,g] += q[person+'peruspvraha']*scale 
        self.infostats_tyotpvraha[t] += q[person+'tyotpvraha']*scale
        self.infostats_tyotpvraha_group[t,g] += q[person+'tyotpvraha']*scale
        self.infostats_asumistuki[t] += q[person+'asumistuki']*scale
        self.infostats_asumistuki_group[t,g] += q[person+'asumistuki']*scale
        self.infostats_valtionvero[t] += q[person+'valtionvero']*scale
        self.infostats_valtionvero_group[t,g] += q[person+'valtionvero']*scale
        self.infostats_valtionvero_distrib[t,newemp] += q[person+'valtionvero']*scale
        self.infostats_kunnallisvero[t] += q[person+'kunnallisvero']*scale
        self.infostats_kunnallisvero_group[t,g] += q[person+'kunnallisvero']*scale
        self.infostats_kunnallisvero_distrib[t,newemp] += q[person+'kunnallisvero']*scale
        self.infostats_ptel[t] += q[person+'ptel']*scale
        self.infostats_ptel_group[t,g] += q[person+'ptel']*scale
        self.infostats_tyotvakmaksu[t] += q[person+'tyotvakmaksu']*scale
        self.infostats_tyotvakmaksu_group[t,g] += q[person+'tyotvakmaksu']*scale
        self.infostats_kokoelake[t] += q[person+'kokoelake']*scale
        self.infostats_kokoelake_group[t,g] += q[person+'kokoelake']*scale
        self.infostats_lapsilisa[t] += q[person+'lapsilisa']*scale # tämä taidetaan skaalata väärin FIXME
        self.infostats_elatustuki[t] += q[person+'elatustuki']*scale
        self.infostats_lapsilisa_group[t,g] += q[person+'lapsilisa']*scale
        self.infostats_elatustuki_group[t,g] += q[person+'elatustuki']*scale
        self.infostats_opintotuki[t] += q[person+'opintotuki']*scale
        self.infostats_opintotuki_group[t,g] += q[person+'opintotuki']*scale
        self.infostats_isyyspaivaraha[t] += q[person+'isyyspaivaraha']*scale
        self.infostats_aitiyspaivaraha[t] += q[person+'aitiyspaivaraha']*scale
        self.infostats_isyyspaivaraha_group[t,g] += q[person+'isyyspaivaraha']*scale
        self.infostats_aitiyspaivaraha_group[t,g] += q[person+'aitiyspaivaraha']*scale
        self.infostats_kotihoidontuki[t] += q[person+'kotihoidontuki']*scale
        self.infostats_kotihoidontuki_group[t,g] += q[person+'kotihoidontuki']*scale
        self.infostats_sairauspaivaraha[t] += q[person+'sairauspaivaraha']*scale
        self.infostats_sairauspaivaraha_group[t,g] += q[person+'sairauspaivaraha']*scale
        self.infostats_toimeentulotuki[t] += q[person+'toimeentulotuki']*scale
        self.infostats_toimeentulotuki_group[t,g] += q[person+'toimeentulotuki']*scale
        self.infostats_pvhoitomaksu[t] += q[person+'pvhoito']*scale
        self.infostats_pvhoitomaksu_group[t,g] += q[person+'pvhoito']*scale
        
        if self.version in self.complexmodels:
            self.infostats_tulot_netto[t] += q[person+'netto']*scale # vuositasolla, huomioi alv:n
            self.infostats_tulot_netto_emp[t,newemp] += q[person+'netto']*scale # vuositasolla, huomioi alv:n
            self.infostats_tulot_netto_group[t,g] += q[person+'netto']*scale # vuositasolla, huomioi alv:n
            self.infostats_tyoelake[t] += q[person+'tyoelake']*scale
            self.infostats_tyoelake_group[t,g] += q[person+'tyoelake']*scale
            self.infostats_tkelake[t] += q[person+'tyokyvyttomyyselake']*scale 
            self.infostats_tkelake_group[t,g] += q[person+'tyokyvyttomyyselake']*scale 
            self.infostats_oveelake[t] += q[person+'osittainenvanhuuselake']*scale
            self.infostats_oveelake_group[t,g] += q[person+'osittainenvanhuuselake']*scale
            self.infostats_veelake[t] += q[person+'vanhuuselake']*scale
            self.infostats_veelake_group[t,g] += q[person+'vanhuuselake']*scale
            self.infostats_kansanelake[t] += q[person+'kansanelake']*scale
            self.infostats_kansanelake_group[t,g] += q[person+'kansanelake']*scale
            self.infostats_poptulot_netto[t,n] = q[person+'netto']*scale
            if self.save_pop:
                self.infostats_pop_paidpension[t,n] = q[person+'kokoelake']*scale
                self.infostats_pop_tyoelake[t,n] = q[person+'tyoelake']*scale
                self.infostats_pop_kansanelake[t,n] = q[person+'kansanelake']*scale
                self.infostats_pop_takuuelake[t,n] = q[person+'takuuelake']*scale
                self.infostats_paid_tyel_pension[t,n] = q[person+'puhdas_tyoelake']*scale
                self.infostats_pop_tyelpremium[t,n] = q[person+'tyel_kokomaksu']*scale
                self.infostats_pop_wage[t,n] = q[person+'palkkatulot']*scale # at annual level
                self.infostats_pop_emtr[t,n] = q[person+'emtr']
                self.infostats_pop_tva[t,n] = q[person+'tva']
                self.infostats_pop_aitiyspaivaraha[t,n] = q[person+'aitiyspaivaraha'] # €/kk
                self.infostats_pop_sairauspaivaraha[t,n] = q[person+'sairauspaivaraha'] # €/kk
                self.infostats_pop_potential_wage[t,n] = q[person+'potential_wage']*self.timestep # ei skaalausta kuukausilla, koska on jo vuositasossa *scale
                if self.stat_pop_diswage5y[n,0]<1.0:
                    self.stat_pop_diswage5y[n,0] += q[person+'dis_wage5y']
                self.infostats_npv0[n] = q[person+'multiplier']
            #self.infostats_takuuelake[t] += q[person+'takuuelake']*scale
        else:
            self.infostats_tulot_netto[t] += q['kateen']*scale # legacy for v1-3
            self.infostats_tulot_netto_emp[t,newemp] += q[person+'netto']*scale # vuositasolla, huomioi alv:n
            self.infostats_poptulot_netto[t,n] = q['kateen']*scale
            self.infostats_tyoelake[t] += q[person+'elake_maksussa']*scale
            
        self.infostats_tyelpremium[t] += q[person+'tyel_kokomaksu']*scale
        self.infostats_tyelpremium_group[t,g] += q[person+'tyel_kokomaksu']*scale
        self.infostats_sairausvakuutus[t] += q[person+'sairausvakuutusmaksu']*scale
        self.infostats_sairausvakuutus_group[t,g] += q[person+'sairausvakuutusmaksu']*scale
        self.infostats_ylevero[t] += q[person+'ylevero']*scale
        self.infostats_ylevero_group[t,g] += q[person+'ylevero']*scale
        self.infostats_ylevero_distrib[t,newemp] += q[person+'ylevero']*scale
        self.infostats_equivalent_income[t] += q[person+'eq']*self.timestep # already at annual level
        if 'alv' in q:
            self.infostats_alv[t] += q[person+'alv']*scale
            self.infostats_alv_group[t,g] += q[person+'alv']*scale
            
    # muuttoliikkeen aikasarjat (n_time,1), summataan yhdistettäessä ja tallennetaan
    MIGRATION_STATS = ('stat_emigrated','stat_returned','stat_immigrated','stat_abroad','stat_tyoelake_abroad','stat_taxes_abroad')

    # scale_sim():n tilakohtaisiksi keskiarvoiksi muuttamat muuttujat ja niiden painot
    AVERAGED_BY_EMPSTATE = ('stat_tyoura','time_in_state','stat_wage_reduction','stat_unemp_after_ra',
                            'stat_paidpension','stat_pension','salaries_emp')
    AVERAGED_BY_GEMPSTATE = ('stat_wage_reduction_g','infostats_ove_g')

    def append_episodestat(self,cc):
        '''
        Lisää toisen prosessin tulokset. Molemmat on skaalattu scale_sim():llä, joten keskiarvot
        yhdistetään tilamäärillä painottaen; summat lasketaan yhteen. Tehtävä ennen kuin
        empstate ja gempstate summataan.
        '''
        # yhdistetään simuloidut määrät; painotus tehdään vasta, kun yhdistetyt tulokset ladataan
        self.remove_group_weights()
        cc.remove_group_weights()

        n_emps1=self.n_employment
        n_emps2=cc.n_employment

        for name in self.AVERAGED_BY_EMPSTATE:
            setattr(self,name,self.weighted_mean(getattr(self,name),self.empstate,getattr(cc,name),cc.empstate))
        for name in self.AVERAGED_BY_GEMPSTATE:
            setattr(self,name,self.weighted_mean(getattr(self,name),self.gempstate,getattr(cc,name),cc.gempstate))
        
        self.empstate += cc.empstate
        self.emp_htv += cc.emp_htv
        self.infostats_pt_act += cc.infostats_pt_act
        self.gempstate += cc.gempstate
        self.deceiced += cc.deceiced
        self.alive += cc.alive
        self.galive += cc.galive
        self.rewstate += cc.rewstate
        self.poprewstate = np.append(self.poprewstate,cc.poprewstate,axis=1)
        self.siirtyneet += cc.siirtyneet
        self.siirtyneet_det += cc.siirtyneet_det
        self.pysyneet += cc.pysyneet
        #self.siirtyneet_det += cc.siirtyneet_det
        if self.minimal:
            self.aveV = np.append(self.aveV[:,:self.n_pop],cc.aveV[:,:cc.n_pop],axis=1)
        self.stat_toe += cc.stat_toe
        self.out_of_work += cc.out_of_work
        self.infostats_taxes += cc.infostats_taxes
        self.infostats_taxes_group += cc.infostats_taxes_group
        self.infostats_wagetaxes += cc.infostats_wagetaxes
        self.infostats_wagetaxes_group += cc.infostats_wagetaxes_group
        self.infostats_taxes_distrib += cc.infostats_taxes_distrib
        self.infostats_etuustulo += cc.infostats_etuustulo
        self.infostats_etuustulo_group += cc.infostats_etuustulo_group
        self.infostats_perustulo += cc.infostats_perustulo
        self.infostats_palkkatulo += cc.infostats_palkkatulo
        self.infostats_palkkatulo_emp += cc.infostats_palkkatulo_emp
        self.infostats_palkkatulo_eielakkeella += cc.infostats_palkkatulo_eielakkeella
        self.infostats_palkkatulo_group += cc.infostats_palkkatulo_group
        self.infostats_palkkatulo_eielakkeella_group += cc.infostats_palkkatulo_eielakkeella_group
        self.infostats_ansiopvraha += cc.infostats_ansiopvraha
        self.infostats_ansiopvraha_group += cc.infostats_ansiopvraha_group
        self.infostats_tyotpvraha += cc.infostats_tyotpvraha
        self.infostats_tyotpvraha_group += cc.infostats_tyotpvraha_group
        self.infostats_peruspvraha += cc.infostats_peruspvraha
        self.infostats_peruspvraha_group += cc.infostats_peruspvraha_group
        self.infostats_asumistuki += cc.infostats_asumistuki
        self.infostats_asumistuki_group += cc.infostats_asumistuki_group
        self.infostats_valtionvero += cc.infostats_valtionvero
        self.infostats_valtionvero_group += cc.infostats_valtionvero_group
        self.infostats_kunnallisvero += cc.infostats_kunnallisvero
        self.infostats_kunnallisvero_group += cc.infostats_kunnallisvero_group
        self.infostats_kunnallisvero_distrib += cc.infostats_kunnallisvero_distrib
        self.infostats_valtionvero_distrib += cc.infostats_valtionvero_distrib
        self.infostats_ptel += cc.infostats_ptel
        self.infostats_ptel_group += cc.infostats_ptel_group
        self.infostats_tyotvakmaksu += cc.infostats_tyotvakmaksu
        self.infostats_tyotvakmaksu_group += cc.infostats_tyotvakmaksu_group
        self.infostats_tyoelake += cc.infostats_tyoelake
        self.infostats_tyoelake_group += cc.infostats_tyoelake_group
        self.infostats_tkelake += cc.infostats_tkelake
        self.infostats_tkelake_group += cc.infostats_tkelake_group
        self.infostats_oveelake += cc.infostats_oveelake
        self.infostats_oveelake_group += cc.infostats_oveelake_group
        self.infostats_veelake += cc.infostats_veelake
        self.infostats_veelake_group += cc.infostats_veelake_group
        self.infostats_kansanelake += cc.infostats_kansanelake
        self.infostats_kansanelake_group += cc.infostats_kansanelake_group
        self.infostats_kokoelake += cc.infostats_kokoelake
        self.infostats_kokoelake_group += cc.infostats_kokoelake_group
        self.infostats_lapsilisa += cc.infostats_lapsilisa
        self.infostats_elatustuki += cc.infostats_elatustuki
        self.infostats_opintotuki += cc.infostats_opintotuki
        self.infostats_opintotuki_group += cc.infostats_opintotuki_group
        self.infostats_isyyspaivaraha += cc.infostats_isyyspaivaraha
        self.infostats_aitiyspaivaraha += cc.infostats_aitiyspaivaraha
        self.infostats_lapsilisa_group += cc.infostats_lapsilisa_group
        self.infostats_elatustuki_group += cc.infostats_elatustuki_group
        self.infostats_isyyspaivaraha_group += cc.infostats_isyyspaivaraha_group
        self.infostats_aitiyspaivaraha_group += cc.infostats_aitiyspaivaraha_group
        self.infostats_kotihoidontuki += cc.infostats_kotihoidontuki
        self.infostats_kotihoidontuki_group += cc.infostats_kotihoidontuki_group
        self.infostats_sairauspaivaraha += cc.infostats_sairauspaivaraha
        self.infostats_sairauspaivaraha_group += cc.infostats_sairauspaivaraha_group
        self.infostats_toimeentulotuki += cc.infostats_toimeentulotuki
        self.infostats_toimeentulotuki_group += cc.infostats_toimeentulotuki_group
        self.infostats_tulot_netto += cc.infostats_tulot_netto
        self.infostats_tulot_netto_group += cc.infostats_tulot_netto_group
        
        self.infostats_tulot_netto_emp += cc.infostats_tulot_netto_emp
        self.infostats_pinkslip += cc.infostats_pinkslip
        self.infostats_tyelpremium += cc.infostats_tyelpremium
        self.infostats_tyelpremium_group += cc.infostats_tyelpremium_group
        self.popempstate = np.append(self.popempstate,cc.popempstate,axis=1)
        self.popstartage = np.append(self.popstartage[:self.n_pop],cc.popstartage[:cc.n_pop])
        self.popemigrated = np.append(self.popemigrated[:self.n_pop],cc.popemigrated[:cc.n_pop])
        self.popimmigrant = np.append(self.popimmigrant[:self.n_pop],cc.popimmigrant[:cc.n_pop])
        for key in self.MIGRATION_STATS:
            setattr(self,key,getattr(self,key)+getattr(cc,key))

        if self.save_pop:
            self.infostats_group = np.append(self.infostats_group[:,:self.n_pop],cc.infostats_group,axis=0)
            self.tyoll_distrib_bu = np.append(self.tyoll_distrib_bu[:,:self.n_pop],cc.tyoll_distrib_bu[:,:cc.n_pop],axis=1)
            self.unemp_distrib_bu = np.append(self.unemp_distrib_bu[:,:self.n_pop],cc.unemp_distrib_bu[:,:cc.n_pop],axis=1)
            self.popunemprightleft = np.append(self.popunemprightleft[:,:self.n_pop],cc.popunemprightleft[:,:cc.n_pop],axis=1)
            self.popunemprightused = np.append(self.popunemprightused[:,:self.n_pop],cc.popunemprightused[:,:cc.n_pop],axis=1)
            self.stat_unemp_len = np.append(self.stat_unemp_len[:,:self.n_pop],cc.stat_unemp_len[:,:cc.n_pop],axis=1)
            self.infostats_pop_pinkslip = np.append(self.infostats_pop_pinkslip[:,:self.n_pop],cc.infostats_pop_pinkslip[:,:cc.n_pop],axis=1)
            self.infostats_pop_wage_reduction = np.append(self.infostats_pop_wage_reduction[:,:self.n_pop],cc.infostats_pop_wage_reduction[:,:cc.n_pop],axis=1)
            self.infostats_pop_tyelpremium = np.append(self.infostats_pop_tyelpremium[:,:self.n_pop],cc.infostats_pop_tyelpremium[:,:cc.n_pop],axis=1)
            self.infostats_pop_paidpension = np.append(self.infostats_pop_paidpension[:,:self.n_pop],cc.infostats_pop_paidpension[:,:cc.n_pop],axis=1)
            self.infostats_pop_pension = np.append(self.infostats_pop_pension[:,:self.n_pop],cc.infostats_pop_pension[:,:cc.n_pop],axis=1)
            self.infostats_paid_tyel_pension = np.append(self.infostats_paid_tyel_pension[:,:self.n_pop],cc.infostats_paid_tyel_pension[:,:cc.n_pop],axis=1)
            self.infostats_pop_tyoelake = np.append(self.infostats_pop_tyoelake[:,:self.n_pop],cc.infostats_pop_tyoelake[:,:cc.n_pop],axis=1)
            self.infostats_pop_kansanelake = np.append(self.infostats_pop_kansanelake[:,:self.n_pop],cc.infostats_pop_kansanelake[:,:cc.n_pop],axis=1)
            self.infostats_pop_takuuelake = np.append(self.infostats_pop_takuuelake[:,:self.n_pop],cc.infostats_pop_takuuelake[:,:cc.n_pop],axis=1)
            self.infostats_unempwagebasis = np.append(self.infostats_unempwagebasis[:,:self.n_pop],cc.infostats_unempwagebasis[:,:cc.n_pop],axis=1)
            self.infostats_unempwagebasis_acc = np.append(self.infostats_unempwagebasis_acc[:,:self.n_pop],cc.infostats_unempwagebasis_acc[:,:cc.n_pop],axis=1)
            self.infostats_pop_toe = np.append(self.infostats_pop_toe[:,:self.n_pop],cc.infostats_pop_toe[:,:cc.n_pop],axis=1)
            self.infostats_pop_wage = np.append(self.infostats_pop_wage[:,:self.n_pop],cc.infostats_pop_wage[:,:cc.n_pop],axis=1)
            self.infostats_irr_tyel_reduced = np.append(self.infostats_irr_tyel_reduced[:,:self.n_pop],cc.infostats_irr_tyel_reduced[:,:cc.n_pop],axis=0)
            self.infostats_irr_tyel_full = np.append(self.infostats_irr_tyel_full[:,:self.n_pop],cc.infostats_irr_tyel_full[:,:cc.n_pop],axis=0)
            self.infostats_npv0 = np.append(self.infostats_npv0[:,:self.n_pop],cc.infostats_npv0[:,:cc.n_pop],axis=0)
            self.infostats_pop_emtr = np.append(self.infostats_pop_emtr[:,:self.n_pop],cc.infostats_pop_emtr[:,:cc.n_pop],axis=1)
            self.infostats_pop_tva = np.append(self.infostats_pop_tva[:,:self.n_pop],cc.infostats_pop_tva[:,:cc.n_pop],axis=1)
            self.infostats_pop_pt_act = np.append(self.infostats_pop_pt_act[:,:self.n_pop],cc.infostats_pop_pt_act[:,:cc.n_pop],axis=1)
            self.infostats_pop_potential_wage = np.append(self.infostats_pop_potential_wage[:,:self.n_pop],cc.infostats_pop_potential_wage[:,:cc.n_pop],axis=1)
            self.infostats_pop_children_under3 = np.append(self.infostats_pop_children_under3[:,:self.n_pop],cc.infostats_pop_children_under3[:,:cc.n_pop],axis=1)
            self.infostats_pop_children_under7 = np.append(self.infostats_pop_children_under7[:,:self.n_pop],cc.infostats_pop_children_under7[:,:cc.n_pop],axis=1)
            self.infostats_pop_children_under18 = np.append(self.infostats_pop_children_under18[:,:self.n_pop],cc.infostats_pop_children_under18[:,:cc.n_pop],axis=1)
            self.pop_actions = np.append(self.pop_actions[:,:self.n_pop],cc.pop_actions[:,:cc.n_pop],axis=1)
            self.pop_predrew = np.append(self.pop_predrew[:,:self.n_pop],cc.pop_predrew[:,:cc.n_pop],axis=1)
            self.stat_pop_diswage5y = np.append(self.stat_pop_diswage5y[:self.n_pop,:],cc.stat_pop_diswage5y[:cc.n_pop,:],axis=0)
            self.infostats_pop_puoliso = np.append(self.infostats_pop_puoliso[:,:self.n_pop],cc.infostats_pop_puoliso[:,:cc.n_pop],axis=1)
            if self.version in self.recentmodels:
                self.infostats_lleft = np.append(self.infostats_lleft[:,:self.n_pop],cc.infostats_lleft[:,:cc.n_pop],axis=1)
                self.infostats_pop_prefnoise = np.append(self.infostats_pop_prefnoise[:,:self.n_pop],cc.infostats_pop_prefnoise[:,:cc.n_pop],axis=1)
            if getattr(self,'infostats_pop_aitiyspaivaraha',None) is not None and getattr(cc,'infostats_pop_aitiyspaivaraha',None) is not None:
                self.infostats_pop_aitiyspaivaraha = np.append(self.infostats_pop_aitiyspaivaraha[:,:self.n_pop],cc.infostats_pop_aitiyspaivaraha[:,:cc.n_pop],axis=1)
            if getattr(self,'infostats_pop_sairauspaivaraha',None) is not None and getattr(cc,'infostats_pop_sairauspaivaraha',None) is not None:
                self.infostats_pop_sairauspaivaraha = np.append(self.infostats_pop_sairauspaivaraha[:,:self.n_pop],cc.infostats_pop_sairauspaivaraha[:,:cc.n_pop],axis=1)

        self.infostats_poptulot_netto = np.append(self.infostats_poptulot_netto[:,:self.n_pop],cc.infostats_poptulot_netto[:,:cc.n_pop],axis=1)
        self.infostats_sairausvakuutus += cc.infostats_sairausvakuutus
        self.infostats_sairausvakuutus_group += cc.infostats_sairausvakuutus_group
        self.infostats_pvhoitomaksu += cc.infostats_pvhoitomaksu
        self.infostats_pvhoitomaksu_group += cc.infostats_pvhoitomaksu_group
        self.infostats_ylevero += cc.infostats_ylevero
        self.infostats_ylevero_group += cc.infostats_ylevero_group
        self.infostats_ylevero_distrib += cc.infostats_ylevero_distrib
        self.infostats_children_under3 += cc.infostats_children_under3
        #self.infostats_children_born += cc.infostats_children_born
        self.infostats_children_under7 += cc.infostats_children_under7
        self.infostats_children_under18 += cc.infostats_children_under18
        self.infostats_toe += cc.infostats_toe
        self.infostats_ove += cc.infostats_ove
        self.infostats_kassanjasen += cc.infostats_kassanjasen
        self.infostats_equivalent_income += cc.infostats_equivalent_income
        self.infostats_alv += cc.infostats_alv
        self.infostats_alv_group += cc.infostats_alv_group
        self.infostats_humancapital += cc.infostats_humancapital
        if self.version in self.savings_models:
            self.infostats_savings = np.append(self.infostats_savings[:,:self.n_pop],cc.infostats_savings[:,:cc.n_pop],axis=1)
            self.sav_actions = np.append(self.sav_actions[:,:self.n_pop],cc.sav_actions[:,:cc.n_pop],axis=1)

        if self.version in self.complexmodels:
            self.actions += cc.actions
            self.infostats_puoliso += cc.infostats_puoliso
            self.infostats_yksinhuoltaja += cc.infostats_yksinhuoltaja
            self.infostats_lapsiperheita += cc.infostats_lapsiperheita
        else:
            self.actions += cc.actions

        self.n_pop += cc.n_pop

    def add_v0(self,n,act,r,state,newstate,q=None,debug=False,plot=False,aveV=None,pred_r=None):

        emp,_,_,a,_,_=self.env.unwrapped.state_decode(state) # current employment state
        newemp,newpen,newsal,a2,tis,next_wage=self.env.unwrapped.state_decode(newstate)
        g=0
        bu=0
        ove=0
        jasen=0
        puoliso=0

        t=round((a2-self.min_age)*self.inv_timestep)#-1
        if a2>a and newemp>=0: # new state is not reset (age2>age)
            self.empstate[t,newemp] += 1
            self.alive[t] += 1
            self.rewstate[t,newemp] += r
            self.infostats_tulot_netto[t] += q['netto'] # already at annual level
            self.infostats_poptulot_netto[t,n] = q['netto']

            self.poprewstate[t,n] = r
            self.popempstate[t,n] = newemp
            self.salaries_emp[t,newemp] += newsal
            self.time_in_state[t,newemp] += tis
            self.infostats_equivalent_income[t] += q['eq']
            self.infostats_pop_wage[t,n] = newsal
            if self.save_pop:
                self.infostats_pop_pension[t,n] = newpen
                self.pop_actions[t,n] = act
            if self.dynprog and pred_r is not None:
                self.pop_predrew[t,n] = pred_r

            self.actions[t,newemp,act] += 1

            if aveV is not None:
                self.aveV[t,n] = aveV

            if not emp==newemp:
                self.siirtyneet[t,emp] += 1
                self.siirtyneet_det[t,emp,newemp] += 1
            else:
                self.pysyneet[t,emp] += 1
        elif newemp<0:
            self.deceiced[t] += 1
            
    def add_v1(self,n,act,r,state,newstate,q=None,debug=False,plot=False,aveV=None,pred_r=None):
        emp,_,_,_,a,_,_,_,_,_,_,_,_,_=self.env.unwrapped.state_decode(state) # current employment state
        newemp,g,newpen,newsal,a2,tis,paidpens,pink,toe,ura,oof,bu,wr,p=self.env.unwrapped.state_decode(newstate)
        ove=0
        jasen=0
        puoliso=0

        t=round((a2-self.min_age)*self.inv_timestep)#-1
        if a2>a and newemp>=0: # new state is not reset (age2>age)
            if a2>self.min_retirementage and newemp==3:
                newemp=2
            self.empstate[t,newemp] += 1
            self.alive[t] += 1
            self.rewstate[t,newemp] += r
            self.poprewstate[t,n] = r
            
            self.actions[t,newemp,act] += 1
            self.popempstate[t,n] = newemp
            #self.salaries[t,n] = newsal
            self.salaries_emp[t,newemp] += newsal
            self.time_in_state[t,newemp] += tis
            self.infostats_pinkslip[t,newemp] += pink
            self.gempstate[t,newemp,g] += 1
            self.stat_wage_reduction[t,newemp] += wr
            self.stat_wage_reduction_g[t,newemp,g] += wr
            self.galive[t,g] += 1
            self.stat_tyoura[t,newemp] += ura
            self.stat_toe[t,newemp] += toe
            self.stat_pension[t,newemp] += newpen
            self.stat_paidpension[t,newemp] += paidpens
            self.infostats_toe[t] += toe
            self.infostats_ove[t,newemp] += ove
            self.infostats_kassanjasen[t] += jasen
            if self.save_pop:
                self.infostats_group[n,0] = int(g)
                self.pop_actions[t,n] = act
                self.stat_unemp_len[t,n] = tis
                self.popunemprightleft[t,n] = -self.env.unwrapped.unempright_left(newemp,tis,bu,a2,ura)
                self.popunemprightused[t,n] = bu
                self.infostats_pop_wage[t,n] = newsal
                #self.infostats_unempwagebasis[t,n] = uw
                #self.infostats_unempwagebasis_acc[t,n] = uwr
                self.infostats_pop_toe[t,n] = toe
                self.infostats_pop_pinkslip[t,n] = pink
                self.infostats_pop_pension[t,n] = newpen
                #self.infostats_pop_children_under3[t,n] = c3
                #self.infostats_pop_children_under7[t,n] = c7
                #self.infostats_pop_children_under18[t,n] = c18

            #self.infostats_children_under3[t,newemp] += c3
            #self.infostats_children_under7[t,newemp] += c7
            #self.infostats_children_under18[t,newemp] += c18

            if q is not None:
                self.add_taxes(t,q,newemp,n,g)
                    
            if aveV is not None:
                self.aveV[t,n] = aveV

            if not emp==newemp:
                self.siirtyneet[t,emp] += 1
                self.siirtyneet_det[t,emp,newemp] += 1
            else:
                self.pysyneet[t,emp] += 1
        elif newemp<0:
            self.deceiced[t] += 1
            
    def add_v2(self,n,act,r,state,newstate,q=None,debug=False,plot=False,aveV=None,pred_r=None):
        emp,_,_,_,a,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_=self.env.unwrapped.state_decode(state) # current employment state
        newemp,g,newpen,newsal,a2,tis,paidpens,pink,toe,ura,bu,wr,upr,uw,uwr,pr,\
            c3,c7,c18,unemp_left,aa,toe58=self.env.unwrapped.state_decode(newstate)
        ove=0
        jasen=0
        puoliso=0

        t=round((a2-self.min_age)*self.inv_timestep)#-1
        if a2>a and newemp>=0: # new state is not reset (age2>age)
            if a2>self.min_retirementage and newemp==3:
                newemp=2
            self.empstate[t,newemp] += 1
            self.alive[t] += 1
            self.rewstate[t,newemp] += r
            self.poprewstate[t,n] = r
            
            self.actions[t,newemp,act] += 1
            self.popempstate[t,n] = newemp
            self.salaries_emp[t,newemp] += newsal
            self.time_in_state[t,newemp] += tis
            self.infostats_pinkslip[t,newemp] += pink
            self.gempstate[t,newemp,g] += 1
            self.stat_wage_reduction[t,newemp] += wr
            self.stat_wage_reduction_g[t,newemp,g] += wr
            self.galive[t,g] += 1
            self.stat_tyoura[t,newemp] += ura
            self.stat_toe[t,newemp] += toe
            self.stat_pension[t,newemp] += newpen
            self.stat_paidpension[t,newemp] += paidpens
            self.infostats_toe[t] += toe
            self.infostats_ove[t,newemp] += ove
            self.infostats_kassanjasen[t] += jasen
            if self.save_pop:
                self.infostats_group[n,0] = int(g)
                self.pop_actions[t,n] = act
                self.stat_unemp_len[t,n] = tis
                self.popunemprightleft[t,n] = -self.env.unwrapped.unempright_left(newemp,tis,bu,a2,ura)
                self.popunemprightused[t,n] = bu
                self.infostats_unempwagebasis[t,n] = uw
                self.infostats_unempwagebasis_acc[t,n] = uwr
                self.infostats_pop_wage[t,n] = newsal
                self.infostats_pop_toe[t,n] = toe
                self.infostats_pop_pinkslip[t,n] = pink
                self.infostats_pop_pension[t,n] = newpen
                self.infostats_pop_children_under3[t,n] = c3
                self.infostats_pop_children_under7[t,n] = c7
                self.infostats_pop_children_under18[t,n] = c18

            self.infostats_children_under3[t,newemp] += c3
            self.infostats_children_under7[t,newemp] += c7
            self.infostats_children_under18[t,newemp] += c18

            if q is not None:
                self.add_taxes(t,q,newemp,n,g)

            if aveV is not None:
                self.aveV[t,n] = aveV

            if not emp==newemp:
                self.siirtyneet[t,emp] += 1
                self.siirtyneet_det[t,emp,newemp] += 1
            else:
                self.pysyneet[t,emp] += 1
        elif newemp<0:
            self.deceiced[t] += 1
            
    def add_v3(self,n,act,r,state,newstate,q=None,debug=False,plot=False,aveV=None,pred_r=None):

        emp,_,_,_,a,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_=self.env.unwrapped.state_decode(state) # current employment state
        newemp,g,newpen,newsal,a2,tis,paidpens,pink,toe,toek,ura,bu,wr,upr,uw,uwr,pr,\
            c3,c7,c18,unemp_left,aa,toe58,ove,jasen=self.env.unwrapped.state_decode(newstate)
        puoliso=0

        t=round((a2-self.min_age)*self.inv_timestep)#-1
        if a2>a and newemp>=0: # new state is not reset (age2>age)
            if a2>self.min_retirementage and newemp==3:
                newemp=2

            self.empstate[t,newemp] += 1
            self.alive[t] += 1
            self.rewstate[t,newemp] += r
            self.poprewstate[t,n] = r
            
            self.actions[t,newemp,act] += 1
            self.popempstate[t,n] = newemp
            #self.salaries[t,n] = newsal
            self.salaries_emp[t,newemp] += newsal
            self.time_in_state[t,newemp] += tis
            self.infostats_pinkslip[t,newemp] += pink
            self.gempstate[t,newemp,g] += 1
            self.stat_wage_reduction[t,newemp] += wr
            self.stat_wage_reduction_g[t,newemp,g] += wr
            self.galive[t,g] += 1
            self.stat_tyoura[t,newemp] += ura
            self.stat_toe[t,newemp] += toe
            self.stat_pension[t,newemp] += newpen
            self.stat_paidpension[t,newemp] += paidpens
            self.infostats_toe[t] += toe
            self.infostats_ove[t,newemp] += ove
            self.infostats_kassanjasen[t] += jasen
            if self.save_pop:
                self.infostats_group[n,0] = int(g)
                self.pop_actions[t,n] = act
                self.stat_unemp_len[t,n] = tis
                self.popunemprightleft[t,n] = -self.env.unwrapped.unempright_left(newemp,tis,bu,a2,ura)
                self.popunemprightused[t,n] = bu
                self.infostats_unempwagebasis[t,n] = uw
                self.infostats_unempwagebasis_acc[t,n] = uwr
                self.infostats_pop_wage[t,n] = newsal
                self.infostats_pop_toe[t,n] = toe
                self.infostats_pop_pinkslip[t,n] = pink
                self.infostats_pop_pension[t,n] = newpen
                self.infostats_pop_children_under3[t,n] = c3
                self.infostats_pop_children_under7[t,n] = c7
                self.infostats_pop_children_under18[t,n] = c18

            self.infostats_children_under3[t,newemp] += c3
            self.infostats_children_under7[t,newemp] += c7
            self.infostats_children_under18[t,newemp] += c18

            if q is not None:
                self.add_taxes(t,q,newemp,n,g)

            if aveV is not None:
                self.aveV[t,n] = aveV

            if not emp==newemp:
                self.siirtyneet[t,emp] += 1
                self.siirtyneet_det[t,emp,newemp] += 1
            else:
                self.pysyneet[t,emp] += 1
        elif newemp<0:
            self.deceiced[t] += 1                                    

    def add_v4(self,n,act,r,state,newstate,q=None,debug=False,plot=False,aveV=None,pred_r=None):

        emp,_,_,_,a,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,p_tila_vanha,_,_,_,_,_,_,_,_,_,\
            _,_,_,_,_,_,_,_,_,_,_,_,_,_,_=self.env.unwrapped.state_decode(state) # current employment state
        newemp,g,newpen,newsal,a2,tis,paidpens,pink,toe,toek,ura,bu,wr,upr,uw,uwr,pr,\
            c3,c7,c18,unemp_left,aa,toe58,ove,jasen,puoliso,p_tila,p_g,p_w,\
            p_newpen,p_wr,p_paidpens,p_nw,p_bu,p_unemp_benefit_left,\
            p_unemp_after_ra,p_uw,p_uwr,p_aa,p_toe58,p_toe,p_toekesto,p_ura,p_tis,p_pink,p_ove,\
            kansanelake,p_kansanelake,te_maksussa,p_te_maksussa,nw\
            =self.env.unwrapped.state_decode(newstate)

        t=np.round((a2-self.min_age)*self.inv_timestep)#-1
        if a2>a and newemp>=0: # new state is not reset (age2>age) # FIXME: tässä newemp>0
            if a2>self.min_retirementage:
                if newemp==3:
                    newemp=2
                if p_tila==3:
                    p_tila=2
            # edellinen tila samalla luokittelulla, muuten jokainen neljännes näkyisi siirtymänä 3->2
            if a>self.min_retirementage:
                if emp==3:
                    emp=2
                if p_tila_vanha==3:
                    p_tila_vanha=2
                    
            self.empstate[t,newemp] += 1
            self.empstate[t,p_tila] += 1
            if newemp<15:
                self.alive[t] += 1
                self.galive[t,g] += 1
                #self.pop_alive[t,n] = 1
                self.infostats_kassanjasen[t] += jasen
                self.actions[t,newemp,act[0]] += 1
                self.salaries_emp[t,newemp] += newsal
                self.infostats_pinkslip[t,newemp] += pink
                self.stat_toe[t,newemp] += toe
                self.infostats_toe[t] += toe
                if self.save_pop:
                    self.pop_actions[t,n] = act[0]
                    self.infostats_pop_toe[t,n] = toe
                    self.infostats_pop_pinkslip[t,n] = pink
                    self.infostats_pop_pension[t,n] = newpen
                    self.infostats_unempwagebasis[t,n] = uw
                    self.infostats_unempwagebasis_acc[t,n] = uwr
                    self.stat_unemp_len[t,n] = tis
                    self.stat_wage_reduction[t,newemp] += wr
                    self.stat_wage_reduction_g[t,newemp,g] += wr
                self.stat_pension[t,newemp] += newpen
                self.stat_paidpension[t,newemp] += paidpens
                self.stat_unemp_after_ra[t,newemp] += upr
                self.popunemprightleft[t,n] = -self.env.unempright_left(newemp,tis,bu,a2,ura)
                self.popunemprightused[t,n] = bu
                self.infostats_ove[t,newemp] += ove
                self.infostats_ove_g[t,newemp,g] += ove
                self.infostats_puoliso[t,newemp] += puoliso
                if q is not None:
                    self.add_taxes(t,q,newemp,n,g,person='omat_')
                
            if p_tila<15:
                self.alive[t] += 1
                self.galive[t,p_g] += 1
                #self.pop_alive[t,n+1] = 1
                self.infostats_kassanjasen[t] += jasen
                self.actions[t,newemp,act[1]] += 1
                self.salaries_emp[t,p_tila] += p_w
                self.infostats_pinkslip[t,p_tila] += p_pink
                self.stat_toe[t,p_tila] += p_toe
                self.infostats_toe[t] += p_toe
                if self.save_pop:
                    self.pop_actions[t,n+1] = act[1]
                    self.infostats_pop_toe[t,n+1] = p_toe
                    self.infostats_pop_pinkslip[t,n+1] = p_pink
                    self.infostats_pop_pension[t,n+1] = p_newpen
                    self.infostats_unempwagebasis[t,n+1] = p_uw
                    self.infostats_unempwagebasis_acc[t,n+1] = p_uwr
                    self.stat_unemp_len[t,n+1] = p_tis
                    self.stat_wage_reduction[t,p_tila] += p_wr
                    self.stat_wage_reduction_g[t,p_tila,p_g] += p_wr
                self.stat_pension[t,p_tila] += p_newpen
                self.stat_paidpension[t,p_tila] += p_paidpens
                self.stat_unemp_after_ra[t,p_tila] += p_unemp_after_ra
                self.popunemprightleft[t,n+1] = -self.env.unempright_left(p_tila,p_tis,p_bu,a2,p_ura)
                self.popunemprightused[t,n+1] = p_bu
                self.infostats_ove[t,p_tila] += p_ove
                self.infostats_ove_g[t,p_tila,p_g] += p_ove
                self.infostats_puoliso[t,p_tila] += puoliso
                if q is not None:
                    self.add_taxes(t,q,p_tila,n+1,p_g,person='puoliso_')
                
            self.rewstate[t,newemp] += r
            self.rewstate[t,p_tila] += r
            
            self.poprewstate[t,n] = r
            self.poprewstate[t,n+1] = r
            
            # spouse is a first-class citizen
            self.popempstate[t,n] = newemp
            self.popempstate[t,n+1] = p_tila
            self.time_in_state[t,newemp] += tis
            self.time_in_state[t,p_tila] += p_tis
            self.gempstate[t,newemp,g] += 1
            self.gempstate[t,p_tila,p_g] += 1
            self.stat_tyoura[t,newemp] += ura
            self.stat_tyoura[t,p_tila] += p_ura
            #self.infostats_pop_wage[t,n] = newsal
            #self.infostats_pop_wage[t,n+1] = p_w
            if self.save_pop:
                self.infostats_group[n,0] = int(g)
                self.infostats_group[n+1,0] = int(p_g)
                self.infostats_pop_children_under3[t,[n,n+1]] = c3
                self.infostats_pop_children_under7[t,[n,n+1]] = c7
                self.infostats_pop_children_under18[t,[n,n+1]] = c18

            self.infostats_children_under3[t,newemp] += c3
            self.infostats_children_under7[t,newemp] += c7
            self.infostats_children_under18[t,newemp] += c18

            if aveV is not None:
                self.aveV[t,n] = aveV

            if not emp==newemp:
                self.siirtyneet[t,emp] += 1
                self.siirtyneet_det[t,emp,newemp] += 1
            else:
                self.pysyneet[t,emp] += 1
                
            if not p_tila_vanha==p_tila:
                self.siirtyneet[t,p_tila_vanha] += 1
                self.siirtyneet_det[t,p_tila_vanha,p_tila] += 1
            else:
                self.pysyneet[t,p_tila_vanha] += 1
                
        elif newemp<0:
            self.deceiced[t] += 1                                    
            
    def add_v5(self,n,act,r,state,newstate,q=None,debug=False,plot=False,aveV=None,pred_r=None):

        emp,_,_,_,a,_,_,_,_,_,\
            _,_,_,_,_,_,_,_,_,_,\
            _,_,_,_,_,_,p_tila_vanha,_,_,_,\
            _,_,_,_,_,_,_,_,_,_,\
            _,_,_,_,_,_,_,_,_,_,\
            _,_,_,_,_,_,_\
            =self.env.states.state_decode(state) # current employment state
            
        newemp,g,newpen,newsal,a2,tis,paidpens,pink,toe,toek,\
            ura,bu,wr,upr,uw,uwr,pr,c3,c7,c18,\
            unemp_left,aa,toe58,ove,jasen,puoliso,p_tila,p_g,p_w,p_newpen,\
            p_wr,p_paidpens,p_nw,p_bu,p_unemp_benefit_left,p_unemp_after_ra,p_uw,p_uwr,p_aa,p_toe58,\
            p_toe,p_toekesto,p_ura,p_tis,p_pink,p_ove,kansanelake,p_kansanelake,te_maksussa,p_te_maksussa,\
            nw,old_pw,s_old_pw,pt_act,s_pt_act,wbasis,s_wbasis\
            =self.env.states.state_decode(newstate)

        t=round((a2-self.min_age)*self.inv_timestep)#-1
        if a2>a and newemp>=0: # new state is not reset (age2>age) # FIXME: tässä newemp>0
            if a2>self.min_retirementage:
                if newemp==3:
                    newemp=2
                if p_tila==3:
                    p_tila=2
            # edellinen tila samalla luokittelulla, muuten jokainen neljännes näkyisi siirtymänä 3->2
            if a>self.min_retirementage:
                if emp==3:
                    emp=2
                if p_tila_vanha==3:
                    p_tila_vanha=2
                    
            self.empstate[t,newemp] += 1
            self.empstate[t,p_tila] += 1
            if newemp<15:
                self.alive[t] += 1
                self.galive[t,g] += 1
                #self.pop_alive[t,n] = 1
                self.infostats_kassanjasen[t] += jasen
                self.actions[t,newemp,act[0]] += 1
                self.salaries_emp[t,newemp] += newsal
                self.infostats_pinkslip[t,newemp] += pink
                self.stat_toe[t,newemp] += toe
                self.infostats_toe[t] = toe
                if self.save_pop:
                    self.pop_actions[t,n] = act[0]
                    self.infostats_pop_toe[t,n] = toe
                    self.infostats_pop_pinkslip[t,n] = pink
                    self.infostats_pop_pension[t,n] = newpen
                    self.infostats_pop_wage_reduction[t,n] = wr
                    self.infostats_unempwagebasis[t,n] = uw
                    self.infostats_unempwagebasis_acc[t,n] = uwr
                    self.stat_unemp_len[t,n] = tis
                    self.popunemprightleft[t,n] = -self.env.unempright_left(newemp,tis,bu,a2,ura)
                    self.popunemprightused[t,n] = bu
                    self.infostats_pop_pt_act[t,n] = pt_act
                self.stat_pension[t,newemp] += newpen
                self.stat_paidpension[t,newemp] += paidpens
                self.stat_unemp_after_ra[t,newemp] += upr
                self.stat_wage_reduction[t,newemp] += wr
                self.stat_wage_reduction_g[t,newemp,g] += wr
                self.infostats_pt_act[t,newemp,g,pt_act] += 1
                self.infostats_ove[t,newemp] += ove
                self.infostats_ove_g[t,newemp,g] += ove
                if q is not None:
                    self.add_taxes(t,q,newemp,n,g,person='omat_')
                
            if p_tila<15:
                self.alive[t] += 1
                self.galive[t,p_g] += 1
                #self.pop_alive[t,n+1] = 1
                self.infostats_kassanjasen[t] += jasen
                self.actions[t,newemp,act[1]] += 1
                self.salaries_emp[t,p_tila] += p_w
                self.infostats_pinkslip[t,p_tila] += p_pink
                self.stat_toe[t,p_tila] += p_toe
                self.infostats_toe[t] += p_toe
                if self.save_pop:
                    self.pop_actions[t,n+1] = act[1]
                    self.infostats_pop_toe[t,n+1] = p_toe
                    self.infostats_pop_pinkslip[t,n+1] = p_pink
                    self.infostats_pop_pension[t,n+1] = p_newpen
                    self.infostats_pop_wage_reduction[t,n+1] = wr
                    self.infostats_unempwagebasis[t,n+1] = p_uw
                    self.infostats_unempwagebasis_acc[t,n+1] = p_uwr
                    self.stat_unemp_len[t,n+1] = p_tis
                    self.popunemprightleft[t,n+1] = -self.env.unempright_left(p_tila,p_tis,p_bu,a2,p_ura)
                    self.popunemprightused[t,n+1] = p_bu
                    self.infostats_pop_pt_act[t,n+1] = s_pt_act
                self.stat_pension[t,p_tila] += p_newpen
                self.stat_paidpension[t,p_tila] += p_paidpens
                self.stat_unemp_after_ra[t,p_tila] += p_unemp_after_ra
                self.stat_wage_reduction[t,p_tila] += p_wr
                self.stat_wage_reduction_g[t,p_tila,p_g] += p_wr
                self.infostats_pt_act[t,p_tila,p_g,s_pt_act] += 1
                self.infostats_ove[t,p_tila] += p_ove
                self.infostats_ove_g[t,p_tila,p_g] += p_ove
                if q is not None:
                    self.add_taxes(t,q,p_tila,n+1,p_g,person='puoliso_')
                
            self.rewstate[t,newemp] += r
            self.rewstate[t,p_tila] += r
            
            self.poprewstate[t,n] = r
            self.poprewstate[t,n+1] = r
            
            # spouse is a first-class citizen
            self.infostats_puoliso[t,n] = puoliso
            self.infostats_puoliso[t,n+1] = puoliso
            self.popempstate[t,n] = newemp
            self.popempstate[t,n+1] = p_tila
            self.time_in_state[t,newemp] += tis
            self.time_in_state[t,p_tila] += p_tis
            self.gempstate[t,newemp,g] += 1
            self.gempstate[t,p_tila,p_g] += 1
            self.stat_tyoura[t,newemp] += ura
            self.stat_tyoura[t,p_tila] += p_ura
            #self.infostats_pop_wage[t,n] = newsal
            #self.infostats_pop_wage[t,n+1] = p_w
            if self.save_pop:
                self.infostats_group[n,0] = int(g)
                self.infostats_group[n+1,0] = int(p_g)
                self.infostats_pop_children_under3[t,[n,n+1]] = c3
                self.infostats_pop_children_under7[t,[n,n+1]] = c7
                self.infostats_pop_children_under18[t,[n,n+1]] = c18

            self.infostats_children_under3[t,newemp] += c3
            self.infostats_children_under7[t,newemp] += c7
            self.infostats_children_under18[t,newemp] += c18

            if aveV is not None:
                self.aveV[t,n] = aveV

            if not emp==newemp:
                self.siirtyneet[t,emp] += 1
                self.siirtyneet_det[t,emp,newemp] += 1
            else:
                self.pysyneet[t,emp] += 1
                
            if not p_tila_vanha==p_tila:
                self.siirtyneet[t,p_tila_vanha] += 1
                self.siirtyneet_det[t,p_tila_vanha,p_tila] += 1
            else:
                self.pysyneet[t,p_tila_vanha] += 1
                
        elif newemp<0:
            self.deceiced[t] += 1                                                                  
                        
    def add_v6(self,n,act,r,state,newstate,q=None,debug=False,plot=False,aveV=None,pred_r=None):

        emp,_,_,_,a,_,_,_,_,_,\
            _,_,_,_,_,_,_,_,_,_,\
            _,_,_,_,_,_,p_tila_vanha,_,_,_,\
            _,_,_,_,_,_,_,_,_,_,\
            _,_,_,_,_,_,_,_,_,_,\
            _,_,_,_,_,_,_,_,_\
            =self.env.states.state_decode(state) # current employment state
            
        newemp,g,newpen,newsal,a2,tis,paidpens,pink,toe,toek,\
            ura,bu,wr,upr,uw,uwr,pr,c3,c7,c18,\
            unemp_left,aa,toe58,ove,jasen,puoliso,p_tila,p_g,p_w,p_newpen,\
            p_wr,p_paidpens,p_nw,p_bu,p_unemp_benefit_left,p_unemp_after_ra,p_uw,p_uwr,p_aa,p_toe58,\
            p_toe,p_toekesto,p_ura,p_tis,p_pink,p_ove,kansanelake,p_kansanelake,te_maksussa,p_te_maksussa,\
            nw,old_pw,s_old_pw,pt_act,s_pt_act,wbasis,s_wbasis,m_lleft,s_lleft\
            =self.env.states.state_decode(newstate)

        t=round((a2-self.min_age)*self.inv_timestep)#-1
        if a2>a and newemp>=0: # new state is not reset (age2>age) # FIXME: tässä newemp>0
            if a2>self.min_retirementage:
                if newemp==3:
                    newemp=2
                if p_tila==3:
                    p_tila=2
            # edellinen tila samalla luokittelulla, muuten jokainen neljännes näkyisi siirtymänä 3->2
            if a>self.min_retirementage:
                if emp==3:
                    emp=2
                if p_tila_vanha==3:
                    p_tila_vanha=2
                    
            self.empstate[t,newemp] += 1
            self.empstate[t,p_tila] += 1
            if newemp<15:
                self.alive[t] += 1
                self.galive[t,g] += 1
                #self.pop_alive[t,n] = 1
                self.infostats_kassanjasen[t] += jasen
                self.actions[t,newemp,act[0]] += 1
                self.salaries_emp[t,newemp] += newsal
                self.infostats_pinkslip[t,newemp] += pink
                self.stat_toe[t,newemp] += toe
                self.infostats_toe[t] += toe
                if self.save_pop:
                    self.pop_actions[t,n] = act[0]
                    self.infostats_pop_toe[t,n] = toe
                    self.infostats_pop_pinkslip[t,n] = pink
                    self.infostats_pop_pension[t,n] = newpen
                    self.infostats_pop_wage_reduction[t,n] = wr
                    self.infostats_unempwagebasis[t,n] = uw
                    self.infostats_unempwagebasis_acc[t,n] = uwr
                    self.stat_unemp_len[t,n] = tis
                    self.popunemprightleft[t,n] = -self.env.unempright_left(newemp,tis,bu,a2,ura)
                    self.popunemprightused[t,n] = bu
                    self.infostats_pop_pt_act[t,n] = pt_act
                    self.infostats_lleft[t,n] = m_lleft
                self.stat_pension[t,newemp] += newpen
                self.stat_paidpension[t,newemp] += paidpens
                self.stat_unemp_after_ra[t,newemp] += upr
                self.stat_wage_reduction[t,newemp] += wr
                self.stat_wage_reduction_g[t,newemp,g] += wr
                self.infostats_ove[t,newemp] += ove
                self.infostats_pt_act[t,newemp,g,pt_act] += 1
                self.infostats_ove_g[t,newemp,g] += ove
                if q is not None:
                    self.add_taxes(t,q,newemp,n,g,person='omat_')
                
            if p_tila<15:
                self.alive[t] += 1
                self.galive[t,p_g] += 1
                #self.pop_alive[t,n+1] = 1
                self.infostats_kassanjasen[t] += jasen
                self.actions[t,newemp,act[1]] += 1
                self.salaries_emp[t,p_tila] += p_w
                self.infostats_pinkslip[t,p_tila] += p_pink
                self.stat_toe[t,p_tila] += p_toe
                self.infostats_toe[t] += p_toe
                if self.save_pop:
                    self.pop_actions[t,n+1] = act[1]
                    self.infostats_pop_toe[t,n+1] = p_toe
                    self.infostats_pop_pinkslip[t,n+1] = p_pink
                    self.infostats_pop_pension[t,n+1] = p_newpen
                    self.infostats_pop_wage_reduction[t,n+1] = wr
                    self.infostats_unempwagebasis[t,n+1] = p_uw
                    self.infostats_unempwagebasis_acc[t,n+1] = p_uwr
                    self.stat_unemp_len[t,n+1] = p_tis
                    self.popunemprightleft[t,n+1] = -self.env.unempright_left(p_tila,p_tis,p_bu,a2,p_ura)
                    self.popunemprightused[t,n+1] = p_bu
                    self.infostats_pop_pt_act[t,n+1] = s_pt_act
                    self.infostats_lleft[t,n+1] = s_lleft
                self.stat_pension[t,p_tila] += p_newpen
                self.stat_paidpension[t,p_tila] += p_paidpens
                self.stat_unemp_after_ra[t,p_tila] += p_unemp_after_ra
                self.stat_wage_reduction[t,p_tila] += p_wr
                self.stat_wage_reduction_g[t,p_tila,p_g] += p_wr
                self.infostats_pt_act[t,p_tila,p_g,s_pt_act] += 1
                self.infostats_ove[t,p_tila] += p_ove
                self.infostats_ove_g[t,p_tila,p_g] += p_ove
                if q is not None:
                    self.add_taxes(t,q,p_tila,n+1,p_g,person='puoliso_')
                
            self.rewstate[t,newemp] += r
            self.rewstate[t,p_tila] += r
            
            self.poprewstate[t,n] = r
            self.poprewstate[t,n+1] = r
            
            # spouse is a first-class citizen
            self.infostats_puoliso[t,n] = puoliso
            self.infostats_puoliso[t,n+1] = puoliso
            self.popempstate[t,n] = newemp
            self.popempstate[t,n+1] = p_tila
            self.time_in_state[t,newemp] += tis
            self.time_in_state[t,p_tila] += p_tis
            self.gempstate[t,newemp,g] += 1
            self.gempstate[t,p_tila,p_g] += 1
            self.stat_tyoura[t,newemp] += ura
            self.stat_tyoura[t,p_tila] += p_ura
            #self.infostats_pop_wage[t,n] = newsal
            #self.infostats_pop_wage[t,n+1] = p_w
            if self.save_pop:
                self.infostats_group[n,0] = int(g)
                self.infostats_group[n+1,0] = int(p_g)
                self.infostats_pop_children_under3[t,[n,n+1]] = c3
                self.infostats_pop_children_under7[t,[n,n+1]] = c7
                self.infostats_pop_children_under18[t,[n,n+1]] = c18

            self.infostats_children_under3[t,newemp] += c3
            self.infostats_children_under7[t,newemp] += c7
            self.infostats_children_under18[t,newemp] += c18

            if aveV is not None:
                self.aveV[t,n] = aveV

            if not emp==newemp:
                self.siirtyneet[t,emp] += 1
                self.siirtyneet_det[t,emp,newemp] += 1
            else:
                self.pysyneet[t,emp] += 1
                
            if not p_tila_vanha==p_tila:
                self.siirtyneet[t,p_tila_vanha] += 1
                self.siirtyneet_det[t,p_tila_vanha,p_tila] += 1
            else:
                self.pysyneet[t,p_tila_vanha] += 1
                
        elif newemp<0:
            self.deceiced[t] += 1     

    def add_v7(self,n,act,r,state,newstate,q=None,debug=False,plot=False,aveV=None,pred_r=None):

        emp,_,_,_,_,a,_,_,_,_,_,\
            _,_,_,_,_,_,_,_,_,_,\
            _,_,_,_,_,_,p_tila_vanha,_,_,\
            _,_,_,_,_,_,_,_,_,_,\
            _,_,_,_,_,_,_,_,_,_,\
            _,_,_,_,_,_,_,_,_,_,_,_,_,_,\
            _,_,_,_\
            =self.env.states.state_decode(state) # current employment state
            
        newemp,g,p_g,newpen,newsal,a2,tis,paidpens,pink,toe,toek,\
            ura,bu,wr,upr,uw,uwr,pr,c3,c7,c18,\
            unemp_left,aa,toe58,ove,jasen,puoliso,p_tila,p_w,p_newpen,\
            p_wr,p_paidpens,p_nw,p_bu,p_unemp_benefit_left,p_unemp_after_ra,p_uw,p_uwr,p_aa,p_toe58,\
            p_toe,p_toekesto,p_ura,p_tis,p_pink,p_ove,kansanelake,p_kansanelake,te_maksussa,p_te_maksussa,\
            nw,old_pw,s_old_pw,pt_act,s_pt_act,wbasis,s_wbasis,m_lleft,s_lleft,m_ud,s_ud,\
            time_to_marriage,time_to_divorce,until_birth,\
            main_until_student,spouse_until_student,main_until_outsider,spouse_until_outsider\
            =self.env.states.state_decode(newstate)

        t=round((a2-self.min_age)*self.inv_timestep)#-1
        if a2>a and newemp>=0: # new state is not reset (age2>age) 
            if a2>self.min_retirementage:
                if newemp==3:
                    newemp=2
                if p_tila==3:
                    p_tila=2
            # edellinen tila samalla luokittelulla, muuten jokainen neljännes näkyisi siirtymänä 3->2
            if a>self.min_retirementage:
                if emp==3:
                    emp=2
                if p_tila_vanha==3:
                    p_tila_vanha=2

            if newemp==12 and act[0]>0: # töissä oleva opiskelija
                newemp=16
            if p_tila==12 and act[1]>0: # töissä oleva opiskelija
                p_tila=16

            self.empstate[t,newemp] += 1
            self.empstate[t,p_tila] += 1
            if newemp!= 15:
                self.alive[t] += 1
                self.galive[t,g] += 1
                #self.pop_alive[t,n] = 1
                self.infostats_kassanjasen[t] += jasen
                self.actions[t,newemp,act[0]] += 1
                self.salaries_emp[t,newemp] += newsal
                self.infostats_pinkslip[t,newemp] += pink
                self.stat_toe[t,newemp] += toe
                self.infostats_toe[t] += toe
                if self.save_pop:
                    self.pop_actions[t,n] = act[0]
                    self.infostats_pop_toe[t,n] = toe
                    self.infostats_pop_pinkslip[t,n] = pink
                    self.infostats_pop_pension[t,n] = newpen
                    self.infostats_pop_wage_reduction[t,n] = wr
                    self.infostats_unempwagebasis[t,n] = uw
                    self.infostats_unempwagebasis_acc[t,n] = uwr
                    self.stat_unemp_len[t,n] = tis
                    self.popunemprightleft[t,n] = -self.env.unempright_left(newemp,tis,bu,a2,ura)
                    self.popunemprightused[t,n] = bu
                    self.infostats_pop_pt_act[t,n] = pt_act
                    self.infostats_pop_puoliso[t,n] = puoliso
                    self.infostats_lleft[t,n] = m_lleft

                self.stat_pension[t,newemp] += newpen
                self.stat_paidpension[t,newemp] += paidpens
                self.stat_unemp_after_ra[t,newemp] += upr
                self.stat_wage_reduction[t,newemp] += wr
                self.stat_wage_reduction_g[t,newemp,g] += wr
                self.infostats_pt_act[t,newemp,g,pt_act] += 1
                self.infostats_ove[t,newemp] += ove
                self.infostats_ove_g[t,newemp,g] += ove
                self.infostats_puoliso[t,newemp] += puoliso

                if q is not None:
                    self.add_taxes(t,q,newemp,n,g,person='omat_')
                
            if p_tila != 15:
                self.alive[t] += 1
                self.galive[t,p_g] += 1
                #self.pop_alive[t,n+1] = 1
                self.infostats_kassanjasen[t] += jasen
                self.actions[t,p_tila,act[1]] += 1
                self.salaries_emp[t,p_tila] += p_w
                self.infostats_pinkslip[t,p_tila] += p_pink
                self.stat_toe[t,p_tila] += p_toe
                self.infostats_toe[t] += p_toe
                if self.save_pop:
                    self.pop_actions[t,n+1] = act[1]
                    self.infostats_pop_toe[t,n+1] = p_toe
                    self.infostats_pop_pinkslip[t,n+1] = p_pink
                    self.infostats_pop_pension[t,n+1] = p_newpen
                    self.infostats_pop_wage_reduction[t,n+1] = wr
                    self.infostats_unempwagebasis[t,n+1] = p_uw
                    self.infostats_unempwagebasis_acc[t,n+1] = p_uwr
                    self.stat_unemp_len[t,n+1] = p_tis
                    self.popunemprightleft[t,n+1] = -self.env.unempright_left(p_tila,p_tis,p_bu,a2,p_ura)
                    self.popunemprightused[t,n+1] = p_bu
                    self.infostats_pop_pt_act[t,n+1] = s_pt_act
                    self.infostats_pop_puoliso[t,n+1] = puoliso
                    self.infostats_lleft[t,n+1] = s_lleft

                self.stat_pension[t,p_tila] += p_newpen
                self.stat_paidpension[t,p_tila] += p_paidpens
                self.stat_unemp_after_ra[t,p_tila] += p_unemp_after_ra
                self.stat_wage_reduction[t,p_tila] += p_wr
                self.stat_wage_reduction_g[t,p_tila,p_g] += p_wr
                self.infostats_pt_act[t,p_tila,p_g,s_pt_act] += 1
                self.infostats_ove[t,p_tila] += p_ove
                self.infostats_ove_g[t,p_tila,p_g] += p_ove
                self.infostats_puoliso[t,p_tila] += puoliso
                if q is not None:
                    self.add_taxes(t,q,p_tila,n+1,p_g,person='puoliso_')
                
            self.rewstate[t,newemp] += r
            self.rewstate[t,p_tila] += r
            
            self.poprewstate[t,n] = r
            self.poprewstate[t,n+1] = r

            self.emp_htv[t,g,newemp] += self.parttime_actions[newemp,pt_act]
            self.emp_htv[t,p_g,p_tila] += self.parttime_actions[p_tila,s_pt_act]

            # spouse is a first-class citizen
            self.popempstate[t,n] = newemp
            self.popempstate[t,n+1] = p_tila
            self.time_in_state[t,newemp] += tis
            self.time_in_state[t,p_tila] += p_tis
            self.gempstate[t,newemp,g] += 1
            self.gempstate[t,p_tila,p_g] += 1
            self.stat_tyoura[t,newemp] += ura
            self.stat_tyoura[t,p_tila] += p_ura
            #self.infostats_pop_wage[t,n] = newsal
            #self.infostats_pop_wage[t,n+1] = p_w
            if self.save_pop:
                self.infostats_group[n,0] = int(g)
                self.infostats_group[n+1,0] = int(p_g)
                self.infostats_pop_children_under3[t,[n,n+1]] = c3
                self.infostats_pop_children_under7[t,[n,n+1]] = c7
                self.infostats_pop_children_under18[t,[n,n+1]] = c18

            # for both parents
            self.infostats_children_under3[t,newemp] += c3
            self.infostats_children_under7[t,newemp] += c7
            self.infostats_children_under18[t,newemp] += c18
            self.infostats_children_under3[t,p_tila] += c3
            self.infostats_children_under7[t,p_tila] += c7
            self.infostats_children_under18[t,p_tila] += c18

            if aveV is not None:
                self.aveV[t,n] = aveV

            if not emp==newemp:
                self.siirtyneet[t,emp] += 1
                self.siirtyneet_det[t,emp,newemp] += 1
            else:
                self.pysyneet[t,emp] += 1
                
            if not p_tila_vanha==p_tila:
                self.siirtyneet[t,p_tila_vanha] += 1
                self.siirtyneet_det[t,p_tila_vanha,p_tila] += 1
            else:
                self.pysyneet[t,p_tila_vanha] += 1
                
        elif newemp<0:
            self.deceiced[t] += 1        


    def add_v8(self,n,act,r,state,newstate,q=None,debug=False,plot=False,aveV=None,pred_r=None):

        emp,_,_,_,_,a,_,_,_,_,_,\
            _,_,_,_,_,_,_,_,_,_,\
            _,_,_,_,_,_,p_tila_vanha,_,_,\
            _,_,_,_,_,_,_,_,_,_,\
            _,_,_,_,_,_,_,_,_,_,\
            _,_,_,_,_,_,_,_,_,_,_,_,_,_,\
            _,_,_,_\
            =self.env.states.state_decode(state) # current employment state
            
        newemp,g,p_g,newpen,newsal,a2,tis,paidpens,pink,toe,toek,\
            ura,bu,wr,upr,uw,uwr,pr,c3,c7,c18,\
            unemp_left,aa,toe58,ove,jasen,puoliso,p_tila,p_w,p_newpen,\
            p_wr,p_paidpens,p_nw,p_bu,p_unemp_benefit_left,p_unemp_after_ra,p_uw,p_uwr,p_aa,p_toe58,\
            p_toe,p_toekesto,p_ura,p_tis,p_pink,p_ove,kansanelake,p_kansanelake,te_maksussa,p_te_maksussa,\
            nw,old_pw,s_old_pw,pt_act,s_pt_act,wbasis,s_wbasis,m_lleft,s_lleft,m_ud,s_ud,\
            time_to_marriage,time_to_divorce,until_birth,\
            main_until_student,spouse_until_student,main_until_outsider,spouse_until_outsider\
            =self.env.states.state_decode(newstate)

        t=round((a2-self.min_age)*self.inv_timestep)#-1
        if a2>a and newemp>=0: # new state is not reset (age2>age) 
            if a2>self.min_retirementage:
                if newemp==3:
                    newemp=2
                if p_tila==3:
                    p_tila=2
            # edellinen tila samalla luokittelulla, muuten jokainen neljännes näkyisi siirtymänä 3->2
            if a>self.min_retirementage:
                if emp==3:
                    emp=2
                if p_tila_vanha==3:
                    p_tila_vanha=2

            if newemp==12 and act[0]>0: # töissä oleva opiskelija
                newemp=16
            if p_tila==12 and act[1]>0: # töissä oleva opiskelija
                p_tila=16

            self.empstate[t,newemp] += 1
            self.empstate[t,p_tila] += 1
            if newemp!= 15:
                self.alive[t] += 1
                self.galive[t,g] += 1
                #self.pop_alive[t,n] = 1
                self.infostats_kassanjasen[t] += jasen
                self.actions[t,newemp,act[0]] += 1
                self.salaries_emp[t,newemp] += newsal
                self.infostats_pinkslip[t,newemp] += pink
                self.stat_toe[t,newemp] += toe
                self.infostats_toe[t] += toe
                if self.save_pop:
                    self.pop_actions[t,n] = act[0]
                    self.infostats_pop_toe[t,n] = toe
                    self.infostats_pop_pinkslip[t,n] = pink
                    self.infostats_pop_pension[t,n] = newpen
                    self.infostats_pop_wage_reduction[t,n] = wr
                    self.infostats_unempwagebasis[t,n] = uw
                    self.infostats_unempwagebasis_acc[t,n] = uwr
                    self.stat_unemp_len[t,n] = tis
                    self.popunemprightleft[t,n] = -self.env.unempright_left(newemp,tis,bu,a2,ura)
                    self.popunemprightused[t,n] = bu
                    self.infostats_pop_pt_act[t,n] = pt_act
                    self.infostats_pop_puoliso[t,n] = puoliso
                    self.infostats_lleft[t,n] = m_lleft

                self.stat_pension[t,newemp] += newpen
                self.stat_paidpension[t,newemp] += paidpens
                self.stat_unemp_after_ra[t,newemp] += upr
                self.stat_wage_reduction[t,newemp] += wr
                self.stat_wage_reduction_g[t,newemp,g] += wr
                self.infostats_pt_act[t,newemp,g,pt_act] += 1
                self.infostats_ove[t,newemp] += ove
                self.infostats_ove_g[t,newemp,g] += ove
                self.infostats_puoliso[t,newemp] += puoliso
                if c18>0 and puoliso<1 and p_tila == 15: # mies yksinhuoltaja, jos puoliso kuollut
                    self.infostats_yksinhuoltaja[t] += 1
                    self.infostats_lapsiperheita[t] += 1
                elif c18>0 and puoliso>0:
                    self.infostats_lapsiperheita[t] += 1

                if q is not None:
                    self.add_taxes(t,q,newemp,n,g,person='omat_')
                
            if p_tila != 15:
                self.alive[t] += 1
                self.galive[t,p_g] += 1
                #self.pop_alive[t,n+1] = 1
                self.infostats_kassanjasen[t] += jasen
                self.actions[t,p_tila,act[1]] += 1
                self.salaries_emp[t,p_tila] += p_w
                self.infostats_pinkslip[t,p_tila] += p_pink
                self.stat_toe[t,p_tila] += p_toe
                self.infostats_toe[t] += p_toe
                if self.save_pop:
                    self.pop_actions[t,n+1] = act[1]
                    self.infostats_pop_toe[t,n+1] = p_toe
                    self.infostats_pop_pinkslip[t,n+1] = p_pink
                    self.infostats_pop_pension[t,n+1] = p_newpen
                    self.infostats_pop_wage_reduction[t,n+1] = wr
                    self.infostats_unempwagebasis[t,n+1] = p_uw
                    self.infostats_unempwagebasis_acc[t,n+1] = p_uwr
                    self.stat_unemp_len[t,n+1] = p_tis
                    self.popunemprightleft[t,n+1] = -self.env.unempright_left(p_tila,p_tis,p_bu,a2,p_ura)
                    self.popunemprightused[t,n+1] = p_bu
                    self.infostats_pop_pt_act[t,n+1] = s_pt_act
                    self.infostats_pop_puoliso[t,n+1] = puoliso
                    self.infostats_lleft[t,n+1] = s_lleft

                self.stat_pension[t,p_tila] += p_newpen
                self.stat_paidpension[t,p_tila] += p_paidpens
                self.stat_unemp_after_ra[t,p_tila] += p_unemp_after_ra
                self.stat_wage_reduction[t,p_tila] += p_wr
                self.stat_wage_reduction_g[t,p_tila,p_g] += p_wr
                self.infostats_pt_act[t,p_tila,p_g,s_pt_act] += 1
                self.infostats_ove[t,p_tila] += p_ove
                self.infostats_ove_g[t,p_tila,p_g] += p_ove
                self.infostats_puoliso[t,p_tila] += puoliso
                if c18>0 and puoliso<1:
                    self.infostats_yksinhuoltaja[t] += 1
                    self.infostats_lapsiperheita[t] += 1
                elif c18>0 and newemp==15:
                    self.infostats_lapsiperheita[t] += 1

                if q is not None:
                    self.add_taxes(t,q,p_tila,n+1,p_g,person='puoliso_')
                
            self.rewstate[t,newemp] += r
            self.rewstate[t,p_tila] += r
            
            self.emp_htv[t,g,newemp] += self.parttime_actions[newemp,pt_act]
            self.emp_htv[t,p_g,p_tila] += self.parttime_actions[p_tila,s_pt_act]

            # spouse is a first-class citizen
            self.time_in_state[t,newemp] += tis
            self.time_in_state[t,p_tila] += p_tis
            self.gempstate[t,newemp,g] += 1
            self.gempstate[t,p_tila,p_g] += 1
            self.stat_tyoura[t,newemp] += ura
            self.stat_tyoura[t,p_tila] += p_ura
            #self.infostats_pop_wage[t,n] = newsal
            #self.infostats_pop_wage[t,n+1] = p_w
            self.poprewstate[t,n] = r
            self.poprewstate[t,n+1] = r
            self.popempstate[t,n] = newemp
            self.popempstate[t,n+1] = p_tila
            if self.save_pop:
                self.infostats_group[n,0] = int(g)
                self.infostats_group[n+1,0] = int(p_g)

                self.infostats_pop_children_under3[t,[n,n+1]] = c3
                self.infostats_pop_children_under7[t,[n,n+1]] = c7
                self.infostats_pop_children_under18[t,[n,n+1]] = c18

            # for both parents
            self.infostats_children_under3[t,newemp] += c3
            self.infostats_children_under7[t,newemp] += c7
            self.infostats_children_under18[t,newemp] += c18
            self.infostats_children_under3[t,p_tila] += c3
            self.infostats_children_under7[t,p_tila] += c7
            self.infostats_children_under18[t,p_tila] += c18

            if aveV is not None:
                self.aveV[t,n] = aveV

            if not emp==newemp:
                self.siirtyneet[t,emp] += 1
                self.siirtyneet_det[t,emp,newemp] += 1
            else:
                self.pysyneet[t,emp] += 1
                
            if not p_tila_vanha==p_tila:
                self.siirtyneet[t,p_tila_vanha] += 1
                self.siirtyneet_det[t,p_tila_vanha,p_tila] += 1
            else:
                self.pysyneet[t,p_tila_vanha] += 1
                
        elif newemp<0:
            self.deceiced[t] += 1     



    def add_v9(self,n,act,r,state,newstate,q=None,debug=False,plot=False,aveV=None,pred_r=None):

        emp,_,_,_,_,a,_,_,_,_,_,\
            _,_,_,_,_,_,_,_,_,_,\
            _,_,_,_,_,_,p_tila_vanha,_,_,\
            _,_,_,_,_,_,_,_,_,_,\
            _,_,_,_,_,_,_,_,_,_,\
            _,_,_,_,_,_,_,_,_,_,_,_,_,_,\
            _,_,_,_\
            =self.env.states.state_decode(state) # current employment state
            
        newemp,g,p_g,newpen,newsal,a2,tis,paidpens,pink,toe,toek,\
            ura,bu,wr,upr,uw,uwr,pr,c3,c7,c18,\
            unemp_left,aa,toe58,ove,jasen,puoliso,p_tila,p_w,p_newpen,\
            p_wr,p_paidpens,p_nw,p_bu,p_unemp_benefit_left,p_unemp_after_ra,p_uw,p_uwr,p_aa,p_toe58,\
            p_toe,p_toekesto,p_ura,p_tis,p_pink,p_ove,kansanelake,p_kansanelake,te_maksussa,p_te_maksussa,\
            nw,old_pw,s_old_pw,pt_act,s_pt_act,wbasis,s_wbasis,m_lleft,s_lleft,m_ud,s_ud,\
            time_to_marriage,time_to_divorce,until_birth,\
            main_until_student,spouse_until_student,main_until_outsider,spouse_until_outsider\
            =self.env.states.state_decode(newstate)

        t=round((a2-self.min_age)*self.inv_timestep)#-1
        if a2>a and newemp>=0: # new state is not reset (age2>age) 
            if a2>self.min_retirementage:
                if newemp==3:
                    newemp=2
                if p_tila==3:
                    p_tila=2
            # edellinen tila samalla luokittelulla, muuten jokainen neljännes näkyisi siirtymänä 3->2
            if a>self.min_retirementage:
                if emp==3:
                    emp=2
                if p_tila_vanha==3:
                    p_tila_vanha=2

            #if newemp==12 and act[0]>0: # töissä oleva opiskelija
            #    newemp=16
            #if p_tila==12 and act[1]>0: # töissä oleva opiskelija
            #    p_tila=16

            self.empstate[t,newemp] += 1
            self.empstate[t,p_tila] += 1
            if newemp!= 15:
                self.alive[t] += 1
                self.galive[t,g] += 1
                #self.pop_alive[t,n] = 1
                self.infostats_kassanjasen[t] += jasen
                self.actions[t,newemp,act[0]] += 1
                self.salaries_emp[t,newemp] += newsal
                self.infostats_pinkslip[t,newemp] += pink
                self.stat_toe[t,newemp] += toe
                self.infostats_toe[t] += toe
                if self.save_pop:
                    self.pop_actions[t,n] = act[0]
                    self.infostats_pop_toe[t,n] = toe
                    self.infostats_pop_pinkslip[t,n] = pink
                    self.infostats_pop_pension[t,n] = newpen
                    self.infostats_pop_wage_reduction[t,n] = wr
                    self.infostats_unempwagebasis[t,n] = uw
                    self.infostats_unempwagebasis_acc[t,n] = uwr
                    self.stat_unemp_len[t,n] = tis
                    self.popunemprightleft[t,n] = -self.env.unempright_left(newemp,tis,bu,a2,ura)
                    self.popunemprightused[t,n] = bu
                    self.infostats_pop_pt_act[t,n] = pt_act
                    self.infostats_pop_puoliso[t,n] = puoliso
                    self.infostats_lleft[t,n] = m_lleft

                self.stat_pension[t,newemp] += newpen
                self.stat_paidpension[t,newemp] += paidpens
                self.stat_unemp_after_ra[t,newemp] += upr
                self.stat_wage_reduction[t,newemp] += wr
                self.stat_wage_reduction_g[t,newemp,g] += wr
                self.infostats_pt_act[t,newemp,g,pt_act] += 1
                self.infostats_ove[t,newemp] += ove
                self.infostats_ove_g[t,newemp,g] += ove
                self.infostats_puoliso[t,newemp] += puoliso
                if c18>0 and puoliso<1 and p_tila == 15: # mies yksinhuoltaja, jos puoliso kuollut
                    self.infostats_yksinhuoltaja[t] += 1
                    self.infostats_lapsiperheita[t] += 1
                elif c18>0 and puoliso>0:
                    self.infostats_lapsiperheita[t] += 1

                if q is not None:
                    self.add_taxes(t,q,newemp,n,g,person='omat_')
                
            if p_tila != 15:
                self.alive[t] += 1
                self.galive[t,p_g] += 1
                #self.pop_alive[t,n+1] = 1
                self.infostats_kassanjasen[t] += jasen
                self.actions[t,p_tila,act[1]] += 1
                self.salaries_emp[t,p_tila] += p_w
                self.infostats_pinkslip[t,p_tila] += p_pink
                self.stat_toe[t,p_tila] += p_toe
                self.infostats_toe[t] += p_toe
                if self.save_pop:
                    self.pop_actions[t,n+1] = act[1]
                    self.infostats_pop_toe[t,n+1] = p_toe
                    self.infostats_pop_pinkslip[t,n+1] = p_pink
                    self.infostats_pop_pension[t,n+1] = p_newpen
                    self.infostats_pop_wage_reduction[t,n+1] = wr
                    self.infostats_unempwagebasis[t,n+1] = p_uw
                    self.infostats_unempwagebasis_acc[t,n+1] = p_uwr
                    self.stat_unemp_len[t,n+1] = p_tis
                    self.popunemprightleft[t,n+1] = -self.env.unempright_left(p_tila,p_tis,p_bu,a2,p_ura)
                    self.popunemprightused[t,n+1] = p_bu
                    self.infostats_pop_pt_act[t,n+1] = s_pt_act
                    self.infostats_pop_puoliso[t,n+1] = puoliso
                    self.infostats_lleft[t,n+1] = s_lleft

                self.stat_pension[t,p_tila] += p_newpen
                self.stat_paidpension[t,p_tila] += p_paidpens
                self.stat_unemp_after_ra[t,p_tila] += p_unemp_after_ra
                self.stat_wage_reduction[t,p_tila] += p_wr
                self.stat_wage_reduction_g[t,p_tila,p_g] += p_wr
                self.infostats_pt_act[t,p_tila,p_g,s_pt_act] += 1
                self.infostats_ove[t,p_tila] += p_ove
                self.infostats_ove_g[t,p_tila,p_g] += p_ove
                self.infostats_puoliso[t,p_tila] += puoliso
                if c18>0 and puoliso<1:
                    self.infostats_yksinhuoltaja[t] += 1
                    self.infostats_lapsiperheita[t] += 1
                elif c18>0 and newemp==15:
                    self.infostats_lapsiperheita[t] += 1

                if q is not None:
                    self.add_taxes(t,q,p_tila,n+1,p_g,person='puoliso_')
                
            self.rewstate[t,newemp] += r
            self.rewstate[t,p_tila] += r
            
            self.emp_htv[t,g,newemp] += self.parttime_actions[newemp,pt_act]
            self.emp_htv[t,p_g,p_tila] += self.parttime_actions[p_tila,s_pt_act]

            # spouse is a first-class citizen
            self.time_in_state[t,newemp] += tis
            self.time_in_state[t,p_tila] += p_tis
            self.gempstate[t,newemp,g] += 1
            self.gempstate[t,p_tila,p_g] += 1
            self.stat_tyoura[t,newemp] += ura
            self.stat_tyoura[t,p_tila] += p_ura
            #self.infostats_pop_wage[t,n] = newsal
            #self.infostats_pop_wage[t,n+1] = p_w
            self.poprewstate[t,n] = r
            self.poprewstate[t,n+1] = r
            self.popempstate[t,n] = newemp
            self.popempstate[t,n+1] = p_tila
            if self.save_pop:
                self.infostats_group[n,0] = int(g)
                self.infostats_group[n+1,0] = int(p_g)

                self.infostats_pop_children_under3[t,[n,n+1]] = c3
                self.infostats_pop_children_under7[t,[n,n+1]] = c7
                self.infostats_pop_children_under18[t,[n,n+1]] = c18

            # for both parents
            self.infostats_children_under3[t,newemp] += c3
            self.infostats_children_under7[t,newemp] += c7
            self.infostats_children_under18[t,newemp] += c18
            self.infostats_children_under3[t,p_tila] += c3
            self.infostats_children_under7[t,p_tila] += c7
            self.infostats_children_under18[t,p_tila] += c18

            if aveV is not None:
                self.aveV[t,n] = aveV

            if not emp==newemp:
                self.siirtyneet[t,emp] += 1
                self.siirtyneet_det[t,emp,newemp] += 1
            else:
                self.pysyneet[t,emp] += 1
                
            if not p_tila_vanha==p_tila:
                self.siirtyneet[t,p_tila_vanha] += 1
                self.siirtyneet_det[t,p_tila_vanha,p_tila] += 1
            else:
                self.pysyneet[t,p_tila_vanha] += 1
                
        elif newemp<0:
            self.deceiced[t] += 1    

    def add_v10(self,n,act,r,state,newstate,q=None,debug=False,plot=False,aveV=None,pred_r=None):

        emp,_,_,_,_,a,_,_,_,_,_,\
            _,_,_,_,_,_,_,_,_,_,\
            _,_,_,_,_,_,p_tila_vanha,_,_,\
            _,_,_,_,_,_,_,_,_,_,\
            _,_,_,_,_,_,_,_,_,_,\
            _,_,_,_,_,_,_,_,_,_,_,_,_,_,\
            _,_,_,_\
            =self.env.states.state_decode(state) # current employment state
            
        newemp,g,p_g,newpen,newsal,a2,tis,paidpens,pink,toe,toek,\
            ura,bu,wr,upr,uw,uwr,pr,c3,c7,c18,\
            unemp_left,aa,toe58,ove,jasen,puoliso,p_tila,p_w,p_newpen,\
            p_wr,p_paidpens,p_nw,p_bu,p_unemp_benefit_left,p_unemp_after_ra,p_uw,p_uwr,p_aa,p_toe58,\
            p_toe,p_toekesto,p_ura,p_tis,p_pink,p_ove,kansanelake,p_kansanelake,te_maksussa,p_te_maksussa,\
            nw,old_pw,s_old_pw,pt_act,s_pt_act,wbasis,s_wbasis,m_lleft,s_lleft,m_ud,s_ud,\
            time_to_marriage,time_to_divorce,until_birth,\
            main_until_student,spouse_until_student,main_until_outsider,spouse_until_outsider\
            =self.env.states.state_decode(newstate)

        t=round((a2-self.min_age)*self.inv_timestep)#-1
        if a2>a and newemp>=0: # new state is not reset (age2>age) 
            if a2>self.min_retirementage:
                if newemp==3:
                    newemp=2
                if p_tila==3:
                    p_tila=2
            # edellinen tila samalla luokittelulla, muuten jokainen neljännes näkyisi siirtymänä 3->2
            if a>self.min_retirementage:
                if emp==3:
                    emp=2
                if p_tila_vanha==3:
                    p_tila_vanha=2

            #if newemp==12 and act[0]>0: # töissä oleva opiskelija
            #    newemp=16
            #if p_tila==12 and act[1]>0: # töissä oleva opiskelija
            #    p_tila=16

            self.empstate[t,newemp] += 1
            self.empstate[t,p_tila] += 1
            if newemp!= 15:
                self.alive[t] += 1
                self.galive[t,g] += 1
                #self.pop_alive[t,n] = 1
                self.infostats_kassanjasen[t] += jasen
                self.actions[t,newemp,act[0]] += 1
                self.salaries_emp[t,newemp] += newsal
                self.infostats_pinkslip[t,newemp] += pink
                self.stat_toe[t,newemp] += toe
                self.infostats_toe[t] += toe
                if self.save_pop:
                    self.pop_actions[t,n] = act[0]
                    self.infostats_pop_toe[t,n] = toe
                    self.infostats_pop_pinkslip[t,n] = pink
                    self.infostats_pop_pension[t,n] = newpen
                    self.infostats_pop_wage_reduction[t,n] = wr
                    self.infostats_unempwagebasis[t,n] = uw
                    self.infostats_unempwagebasis_acc[t,n] = uwr
                    self.stat_unemp_len[t,n] = tis
                    self.popunemprightleft[t,n] = -self.env.unempright_left(newemp,tis,bu,a2,ura)
                    self.popunemprightused[t,n] = bu
                    self.infostats_pop_pt_act[t,n] = pt_act
                    self.infostats_pop_puoliso[t,n] = puoliso
                    self.infostats_lleft[t,n] = m_lleft

                self.stat_pension[t,newemp] += newpen
                self.stat_paidpension[t,newemp] += paidpens
                self.stat_unemp_after_ra[t,newemp] += upr
                self.stat_wage_reduction[t,newemp] += wr
                self.stat_wage_reduction_g[t,newemp,g] += wr
                self.infostats_pt_act[t,newemp,g,pt_act] += 1
                self.infostats_ove[t,newemp] += ove
                self.infostats_ove_g[t,newemp,g] += ove
                self.infostats_puoliso[t,newemp] += puoliso
                if c18>0 and puoliso<1 and p_tila == 15: # mies yksinhuoltaja, jos puoliso kuollut
                    self.infostats_yksinhuoltaja[t] += 1
                    self.infostats_lapsiperheita[t] += 1
                elif c18>0 and puoliso>0:
                    self.infostats_lapsiperheita[t] += 1

                if q is not None:
                    self.add_taxes(t,q,newemp,n,g,person='omat_')
                
            if p_tila != 15:
                self.alive[t] += 1
                self.galive[t,p_g] += 1
                #self.pop_alive[t,n+1] = 1
                self.infostats_kassanjasen[t] += jasen
                self.actions[t,p_tila,act[1]] += 1
                self.salaries_emp[t,p_tila] += p_w
                self.infostats_pinkslip[t,p_tila] += p_pink
                self.stat_toe[t,p_tila] += p_toe
                self.infostats_toe[t] += p_toe
                if self.save_pop:
                    self.pop_actions[t,n+1] = act[1]
                    self.infostats_pop_toe[t,n+1] = p_toe
                    self.infostats_pop_pinkslip[t,n+1] = p_pink
                    self.infostats_pop_pension[t,n+1] = p_newpen
                    self.infostats_pop_wage_reduction[t,n+1] = wr
                    self.infostats_unempwagebasis[t,n+1] = p_uw
                    self.infostats_unempwagebasis_acc[t,n+1] = p_uwr
                    self.stat_unemp_len[t,n+1] = p_tis
                    self.popunemprightleft[t,n+1] = -self.env.unempright_left(p_tila,p_tis,p_bu,a2,p_ura)
                    self.popunemprightused[t,n+1] = p_bu
                    self.infostats_pop_pt_act[t,n+1] = s_pt_act
                    self.infostats_pop_puoliso[t,n+1] = puoliso
                    self.infostats_lleft[t,n+1] = s_lleft

                self.stat_pension[t,p_tila] += p_newpen
                self.stat_paidpension[t,p_tila] += p_paidpens
                self.stat_unemp_after_ra[t,p_tila] += p_unemp_after_ra
                self.stat_wage_reduction[t,p_tila] += p_wr
                self.stat_wage_reduction_g[t,p_tila,p_g] += p_wr
                self.infostats_pt_act[t,p_tila,p_g,s_pt_act] += 1
                self.infostats_ove[t,p_tila] += p_ove
                self.infostats_ove_g[t,p_tila,p_g] += p_ove
                self.infostats_puoliso[t,p_tila] += puoliso
                if c18>0 and puoliso<1:
                    self.infostats_yksinhuoltaja[t] += 1
                    self.infostats_lapsiperheita[t] += 1
                elif c18>0 and newemp==15:
                    self.infostats_lapsiperheita[t] += 1

                if q is not None:
                    self.add_taxes(t,q,p_tila,n+1,p_g,person='puoliso_')
                
            self.rewstate[t,newemp] += r
            self.rewstate[t,p_tila] += r
            
            self.emp_htv[t,g,newemp] += self.parttime_actions[newemp,pt_act]
            self.emp_htv[t,p_g,p_tila] += self.parttime_actions[p_tila,s_pt_act]

            # spouse is a first-class citizen
            self.time_in_state[t,newemp] += tis
            self.time_in_state[t,p_tila] += p_tis
            self.gempstate[t,newemp,g] += 1
            self.gempstate[t,p_tila,p_g] += 1
            self.stat_tyoura[t,newemp] += ura
            self.stat_tyoura[t,p_tila] += p_ura
            #self.infostats_pop_wage[t,n] = newsal
            #self.infostats_pop_wage[t,n+1] = p_w
            self.poprewstate[t,n] = r
            self.poprewstate[t,n+1] = r
            self.popempstate[t,n] = newemp
            self.popempstate[t,n+1] = p_tila
            if self.save_pop:
                self.infostats_group[n,0] = int(g)
                self.infostats_group[n+1,0] = int(p_g)

                self.infostats_pop_children_under3[t,[n,n+1]] = c3
                self.infostats_pop_children_under7[t,[n,n+1]] = c7
                self.infostats_pop_children_under18[t,[n,n+1]] = c18

            # for both parents
            self.infostats_children_under3[t,newemp] += c3
            self.infostats_children_under7[t,newemp] += c7
            self.infostats_children_under18[t,newemp] += c18
            self.infostats_children_under3[t,p_tila] += c3
            self.infostats_children_under7[t,p_tila] += c7
            self.infostats_children_under18[t,p_tila] += c18

            if aveV is not None:
                self.aveV[t,n] = aveV

            if not emp==newemp:
                self.siirtyneet[t,emp] += 1
                self.siirtyneet_det[t,emp,newemp] += 1
            else:
                self.pysyneet[t,emp] += 1
                
            if not p_tila_vanha==p_tila:
                self.siirtyneet[t,p_tila_vanha] += 1
                self.siirtyneet_det[t,p_tila_vanha,p_tila] += 1
            else:
                self.pysyneet[t,p_tila_vanha] += 1
                
        elif newemp<0:
            self.deceiced[t] += 1   

    def add_v11(self,n,act,r,state,newstate,q=None,debug=False,plot=False,aveV=None,pred_r=None):

        emp,_,_,_,_,a,_,_,_,_,_,\
            _,_,_,_,_,_,_,_,_,_,\
            _,_,_,_,_,_,p_tila_vanha,_,_,\
            _,_,_,_,_,_,_,_,_,_,\
            _,_,_,_,_,_,_,_,_,_,\
            _,_,_,_,_,_,_,_,_,_,_,_,_,_,\
            _,_,_,_,_,_,_,_\
            =self.env.states.state_decode(state) # current employment state
            
        newemp,g,p_g,newpen,newsal,a2,tis,paidpens,pink,toe,toek,\
            ura,bu,wr,upr,uw,uwr,pr,c3,c7,c18,\
            unemp_left,aa,toe58,ove,jasen,puoliso,p_tila,p_w,p_newpen,\
            p_wr,p_paidpens,p_nw,p_bu,p_unemp_benefit_left,p_unemp_after_ra,p_uw,p_uwr,p_aa,p_toe58,\
            p_toe,p_toekesto,p_ura,p_tis,p_pink,p_ove,kansanelake,p_kansanelake,te_maksussa,p_te_maksussa,\
            nw,old_pw,s_old_pw,pt_act,s_pt_act,wbasis,s_wbasis,m_lleft,s_lleft,m_ud,s_ud,\
            time_to_marriage,time_to_divorce,until_birth,\
            main_until_student,spouse_until_student,main_until_outsider,spouse_until_outsider,main_karenssi,spouse_karenssi,\
            main_hc,p_hc\
            =self.env.states.state_decode(newstate)

        t=round((a2-self.min_age)*self.inv_timestep)#-1
        if a2>a and newemp>=0: # new state is not reset (age2>age) 
            if a2>self.min_retirementage:
                if newemp==3:
                    newemp=2
                if p_tila==3:
                    p_tila=2
            # edellinen tila samalla luokittelulla, muuten jokainen neljännes näkyisi siirtymänä 3->2
            if a>self.min_retirementage:
                if emp==3:
                    emp=2
                if p_tila_vanha==3:
                    p_tila_vanha=2

            #if newemp==12 and act[0]>0: # töissä oleva opiskelija
            #    newemp=16
            #if p_tila==12 and act[1]>0: # töissä oleva opiskelija
            #    p_tila=16

            self.empstate[t,newemp] += 1
            self.empstate[t,p_tila] += 1
            if newemp!= 15:
                self.alive[t] += 1
                self.galive[t,g] += 1
                #self.pop_alive[t,n] = 1
                self.infostats_kassanjasen[t] += jasen
                self.actions[t,newemp,act[0]] += 1
                self.salaries_emp[t,newemp] += newsal
                self.infostats_pinkslip[t,newemp] += pink
                self.stat_toe[t,newemp] += toe
                self.infostats_toe[t] += toe
                if self.save_pop:
                    self.pop_actions[t,n] = act[0]
                    self.infostats_pop_toe[t,n] = toe
                    self.infostats_pop_pinkslip[t,n] = pink
                    self.infostats_pop_pension[t,n] = newpen
                    self.infostats_pop_wage_reduction[t,n] = wr
                    self.infostats_unempwagebasis[t,n] = uw
                    self.infostats_unempwagebasis_acc[t,n] = uwr
                    self.stat_unemp_len[t,n] = tis
                    self.popunemprightleft[t,n] = -self.env.unempright_left(newemp,tis,bu,a2,ura)
                    self.popunemprightused[t,n] = bu
                    self.infostats_pop_pt_act[t,n] = pt_act
                    self.infostats_pop_puoliso[t,n] = puoliso
                    self.infostats_lleft[t,n] = m_lleft

                self.stat_pension[t,newemp] += newpen
                self.stat_paidpension[t,newemp] += paidpens
                self.stat_unemp_after_ra[t,newemp] += upr
                self.stat_wage_reduction[t,newemp] += wr
                self.stat_wage_reduction_g[t,newemp,g] += wr
                self.infostats_pt_act[t,newemp,g,pt_act] += 1
                self.infostats_ove[t,newemp] += ove
                self.infostats_ove_g[t,newemp,g] += ove
                self.infostats_puoliso[t,newemp] += puoliso
                self.infostats_humancapital[t] += main_hc
                if c18>0 and puoliso<1 and p_tila == 15: # mies yksinhuoltaja, jos puoliso kuollut
                    self.infostats_yksinhuoltaja[t] += 1
                    self.infostats_lapsiperheita[t] += 1
                elif c18>0 and puoliso>0:
                    self.infostats_lapsiperheita[t] += 1

                if q is not None:
                    self.add_taxes(t,q,newemp,n,g,person='omat_')
                
            if p_tila != 15:
                self.alive[t] += 1
                self.galive[t,p_g] += 1
                #self.pop_alive[t,n+1] = 1
                self.infostats_kassanjasen[t] += jasen
                self.actions[t,p_tila,act[1]] += 1
                self.salaries_emp[t,p_tila] += p_w
                self.infostats_pinkslip[t,p_tila] += p_pink
                self.stat_toe[t,p_tila] += p_toe
                self.infostats_toe[t] += p_toe
                if self.save_pop:
                    self.pop_actions[t,n+1] = act[1]
                    self.infostats_pop_toe[t,n+1] = p_toe
                    self.infostats_pop_pinkslip[t,n+1] = p_pink
                    self.infostats_pop_pension[t,n+1] = p_newpen
                    self.infostats_pop_wage_reduction[t,n+1] = wr
                    self.infostats_unempwagebasis[t,n+1] = p_uw
                    self.infostats_unempwagebasis_acc[t,n+1] = p_uwr
                    self.stat_unemp_len[t,n+1] = p_tis
                    self.popunemprightleft[t,n+1] = -self.env.unempright_left(p_tila,p_tis,p_bu,a2,p_ura)
                    self.popunemprightused[t,n+1] = p_bu
                    self.infostats_pop_pt_act[t,n+1] = s_pt_act
                    self.infostats_pop_puoliso[t,n+1] = puoliso
                    self.infostats_lleft[t,n+1] = s_lleft

                self.stat_pension[t,p_tila] += p_newpen
                self.stat_paidpension[t,p_tila] += p_paidpens
                self.stat_unemp_after_ra[t,p_tila] += p_unemp_after_ra
                self.stat_wage_reduction[t,p_tila] += p_wr
                self.stat_wage_reduction_g[t,p_tila,p_g] += p_wr
                self.infostats_pt_act[t,p_tila,p_g,s_pt_act] += 1
                self.infostats_ove[t,p_tila] += p_ove
                self.infostats_ove_g[t,p_tila,p_g] += p_ove
                self.infostats_puoliso[t,p_tila] += puoliso
                self.infostats_humancapital[t] += p_hc
                if c18>0 and puoliso<1:
                    self.infostats_yksinhuoltaja[t] += 1
                    self.infostats_lapsiperheita[t] += 1
                elif c18>0 and newemp==15:
                    self.infostats_lapsiperheita[t] += 1

                if q is not None:
                    self.add_taxes(t,q,p_tila,n+1,p_g,person='puoliso_')
                
            self.rewstate[t,newemp] += r
            self.rewstate[t,p_tila] += r
            
            self.emp_htv[t,g,newemp] += self.parttime_actions[newemp,pt_act]
            self.emp_htv[t,p_g,p_tila] += self.parttime_actions[p_tila,s_pt_act]

            # spouse is a first-class citizen
            self.time_in_state[t,newemp] += tis
            self.time_in_state[t,p_tila] += p_tis
            self.gempstate[t,newemp,g] += 1
            self.gempstate[t,p_tila,p_g] += 1
            self.stat_tyoura[t,newemp] += ura
            self.stat_tyoura[t,p_tila] += p_ura
            #self.infostats_pop_wage[t,n] = newsal
            #self.infostats_pop_wage[t,n+1] = p_w
            self.poprewstate[t,n] = r
            self.poprewstate[t,n+1] = r
            self.popempstate[t,n] = newemp
            self.popempstate[t,n+1] = p_tila
            if self.save_pop:
                self.infostats_group[n,0] = int(g)
                self.infostats_group[n+1,0] = int(p_g)

                self.infostats_pop_children_under3[t,[n,n+1]] = c3
                self.infostats_pop_children_under7[t,[n,n+1]] = c7
                self.infostats_pop_children_under18[t,[n,n+1]] = c18

            # for both parents
            self.infostats_children_under3[t,newemp] += c3
            self.infostats_children_under7[t,newemp] += c7
            self.infostats_children_under18[t,newemp] += c18
            self.infostats_children_under3[t,p_tila] += c3
            self.infostats_children_under7[t,p_tila] += c7
            self.infostats_children_under18[t,p_tila] += c18

            if aveV is not None:
                self.aveV[t,n] = aveV

            if not emp==newemp:
                self.siirtyneet[t,emp] += 1
                self.siirtyneet_det[t,emp,newemp] += 1
            else:
                self.pysyneet[t,emp] += 1
                
            if not p_tila_vanha==p_tila:
                self.siirtyneet[t,p_tila_vanha] += 1
                self.siirtyneet_det[t,p_tila_vanha,p_tila] += 1
            else:
                self.pysyneet[t,p_tila_vanha] += 1
                
        elif newemp<0:
            self.deceiced[t] += 1    

    def set_fatherleave_states(self) -> None:
        '''
        Sarake 19 (v12): isyysvapaa ilman työsuhdetta; tila 6 on v12:ssa isyysvapaa työsuhteesta.
        Vanhoissa tuloksissa ei saraketta 19, jolloin kaikki isyysvapaalla olevat ovat tilassa 6.
        '''
        self.fatherleave_nonwork_state = 19 if self.version==12 and self.n_states > 19 else None
        self.fatherleave_states = [6,19] if self.fatherleave_nonwork_state is not None else [6] # kaikki isyysvapaalla olevat

    def employed_states(self,lkm: bool=True) -> list:
        '''
        Työllisten tilastotilat. Lukumäärissä kuten työllisyysasteessa (comp_empratios): työ, osa-aikatyö, ve+työ,
        äitiys- ja isyysvapaa työsuhteesta (5, 6) ja sairauspäiväraha työsuhteesta (14). Henkilötyövuosissa vain työssä olevat.
        '''
        if lkm:
            return [1,5,6,8,9,10,14]
        return [1,8,9,10]

    ABROAD = 18 # tilastotila: ulkomailla (ympäristön tila 16 maastamuuton kanssa)

    def add_abroad_v12(self,n: int,t: int,age: float,emp_old: int,emp: int,k: int,alku: str,q: dict) -> None:
        '''
        Muuttoliikkeen kirjaus henkilölle k aika-askeleella t: maastamuutto (tila -> 18), paluumuutto (18 -> muu kuin 15)
        sekä ulkomailla asuvien lukumäärä, ulkomaille maksettu työeläke ja sen verot.
        Ulkomailla asuvat eivät kuulu elossa oleviin (alive), mutta eläke ja verot sisältyvät summiin (add_taxes).
        '''
        if emp == self.ABROAD:
            if emp_old != self.ABROAD:
                self.stat_emigrated[t] += 1
                if self.popemigrated[k] <= 0:
                    self.popemigrated[k] = age
            self.stat_abroad[t] += 1
            scale = self.timestep*12
            self.stat_tyoelake_abroad[t] += q.get(alku+'tyoelake_ulkomaille',0.0)*scale
            if q.get(alku+'tyoelake_ulkomaille',0.0) > 0:
                self.stat_taxes_abroad[t] += q[alku+'verot']*scale
        elif emp_old == self.ABROAD and emp != 15:
            self.stat_returned[t] += 1

    def comp_migration(self) -> dict:
        '''
        Muuttoliikkeen yhteenveto vuositasolla, skaalattu väestöön kuten comp_budget (paino demog/alive iän mukaan):
        maahan saapuneet, maastamuuttajat ja paluumuuttajat henkeä/v, ulkomailla asuvat (vakaa tila),
        ulkomaille maksettu työeläke ja sen verot €/v.
        '''
        scalex = np.squeeze(self.get_scalex())
        res = {}
        for key,name in (('stat_immigrated','maahanmuuttajia_v'),('stat_emigrated','maastamuuttajia_v'),('stat_returned','paluumuuttajia_v'),
                         ('stat_tyoelake_abroad','tyoelake_ulkomaille_e_v'),('stat_taxes_abroad','verot_ulkomaille_e_v')):
            res[name] = float(np.sum(np.squeeze(getattr(self,key))*scalex))
        res['ulkomailla_henkea'] = float(np.sum(np.squeeze(self.stat_abroad)*scalex))/self.inv_timestep
        return res

    def comp_immigrant_share(self,min_age: float = 18,max_age: float = 64) -> tuple:
        '''
        Ulkomailla syntyneiden osuus Suomessa asuvista (tilat muut kuin 15 ja 18) iän mukaan väestötaulukosta
        (popempstate, popimmigrant). Palauttaa (iät, osuudet vuoden välein, osuus iässä min_age..max_age väestöpainoin).
        '''
        emp = self.popempstate
        resident = (emp != 15) & (emp != self.ABROAD)
        imm = resident & (self.popimmigrant[None,:emp.shape[1]] > 0)
        ages = self.min_age+np.arange(emp.shape[0])*self.timestep
        pw = self.get_pop_weights()[:emp.shape[0]]
        n_res = np.sum(resident*pw,axis=1,dtype=float)
        n_imm = np.sum(imm*pw,axis=1,dtype=float)
        years = np.arange(int(self.min_age),int(np.max(ages))+1)
        share = np.array([n_imm[(ages>=y)&(ages<y+1)].sum()/max(1.0,n_res[(ages>=y)&(ages<y+1)].sum()) for y in years])
        mask = (ages>=min_age)&(ages<max_age+1)
        scalex = np.squeeze(self.get_scalex())
        total = float(np.sum((n_imm*scalex)[mask])/max(1.0,np.sum((n_res*scalex)[mask])))
        return years,share,total

    def comp_immigrant_counts(self,emp: np.ndarray,kaikkitilat: list) -> dict:
        '''
        Ulkomaalaistaustaisten (popimmigrant) lukumäärä Suomessa asuvista väestötasolle skaalattuna, kaikki iät ja 18-64.
        emp: väestötasolle skaalattu tilajakauma (aika x tilat, kuten comp_participants); kunkin ajanhetken asukasmäärä
        jaetaan ulkomaalaistaustaisiin väestötaulukon (popempstate) osuuden mukaan. Tyhjä, jos taustatietoa ei ole.
        '''
        imm_pop = getattr(self,'popimmigrant',None)
        if imm_pop is None or not np.any(imm_pop > 0) or getattr(self,'popempstate',None) is None:
            return {}
        pop = self.popempstate
        resident = (pop != 15) & (pop != self.ABROAD)
        pw = self.get_pop_weights()[:pop.shape[0]]
        n_res = np.sum(resident*pw,axis=1,dtype=float)
        n_imm = np.sum((resident & (imm_pop[None,:pop.shape[1]] > 0))*pw,axis=1,dtype=float)
        osuus = n_imm/np.maximum(1.0,n_res)
        asukkaita = np.sum(emp[:,kaikkitilat],axis=1)
        n = min(len(osuus),len(asukkaita))
        ulk = osuus[:n]*asukkaita[:n]
        a0,a1 = self.map_age(18),min(n,self.map_age(65))
        return {self.labels.get('ulkomaalaistaustaisia','ulkomaalaistaustaisia'): float(np.sum(ulk)),
                self.labels.get('ulkomaalaistaustaisia 18-64','ulkomaalaistaustaisia 18-64'): float(np.sum(ulk[a0:a1]))}

    def comp_emprate_by_background(self,min_age: float = 20,max_age: float = 64) -> dict:
        '''
        Työllisyysaste (%) taustan (kaikki, suom, ulk) ja sukupuolen (kaikki, miehet, naiset) mukaan väestötaulukosta
        (popempstate, popimmigrant, infostats_group). Työllisiä ovat tilat kuten comp_empratios: kokoaikatyö 1,
        äitiys- ja isyysvapaa työsuhteella 5 ja 6, ve+työ 8 ja 9, osatyö 10, sv-päiväraha työsuhteella 14.
        Nimittäjänä Suomessa asuvat (ei kuolleet 15 eikä ulkomailla 18).
        Palauttaa {'ages': kokonaislukuiät, 'profile': {(tausta,sukupuoli): aste iän mukaan},
                   'rate': {(tausta,sukupuoli): aste iässä min_age..max_age}, 'n': henkilöaskeleet}.
        Tyhjä, jos taustatietoa ei ole.
        '''
        imm_pop = getattr(self,'popimmigrant',None)
        if imm_pop is None or not np.any(imm_pop > 0) or getattr(self,'popempstate',None) is None:
            return {}
        emp = self.popempstate
        n = emp.shape[1]
        resident = (emp != 15) & (emp != self.ABROAD)
        employed = np.isin(emp,[1,5,6,8,9,10,14]) & resident
        imm = imm_pop[:n] > 0
        women = self.infostats_group[:n,0] >= 3
        pw = self.get_pop_weights()[:emp.shape[0]]
        ages = self.min_age+np.arange(emp.shape[0])*self.timestep
        years = np.arange(int(self.min_age),int(np.max(ages))+1)
        yi = np.floor(ages).astype(int)-int(self.min_age)
        out = {'ages': years,'profile': {},'rate': {},'n': {}}
        mask_age = (ages >= min_age) & (ages < max_age+1)
        for tausta,bm in (('kaikki',np.ones(n,bool)),('suom',~imm),('ulk',imm)):
            for sukupuoli,sm in (('kaikki',np.ones(n,bool)),('miehet',~women),('naiset',women)):
                cols = bm & sm
                res_t = np.sum(resident[:,cols]*pw[:,cols],axis=1,dtype=float)
                emp_t = np.sum(employed[:,cols]*pw[:,cols],axis=1,dtype=float)
                res_y = np.bincount(yi,weights=res_t,minlength=len(years))
                emp_y = np.bincount(yi,weights=emp_t,minlength=len(years))
                with np.errstate(invalid='ignore',divide='ignore'):
                    out['profile'][(tausta,sukupuoli)] = np.where(res_y > 0,100*emp_y/np.maximum(res_y,1),np.nan)
                out['rate'][(tausta,sukupuoli)] = 100*emp_t[mask_age].sum()/max(1.0,res_t[mask_age].sum())
                out['n'][(tausta,sukupuoli)] = int(resident[:,cols][mask_age].sum())
        return out

    def comp_couple_background(self,min_age: float = 18,max_age: float = 64) -> dict:
        '''
        Parien taustarakenne henkilöaskelina väestötaulukosta (popempstate, popimmigrant, infostats_pop_puoliso):
        Suomessa asuvista min_age..max_age-vuotiaista parisuhteessa olevien osuus ja niistä puolison taustan mukaan.
        Henkilön n puoliso on n^1 (päähenkilö parillinen, puoliso pariton). Tyhjä, jos tietoja ei ole.
        '''
        if getattr(self,'infostats_pop_puoliso',None) is None or not np.any(getattr(self,'popimmigrant',np.zeros(1)) > 0):
            return {}
        emp = self.popempstate
        n = emp.shape[1] - emp.shape[1] % 2
        emp = emp[:,:n]
        imm = self.popimmigrant[:n] > 0
        imm_partner = imm[np.arange(n) ^ 1]
        ages = self.min_age+np.arange(emp.shape[0])*self.timestep
        rows = (ages >= min_age) & (ages < max_age+1)
        resident = (emp != 15) & (emp != self.ABROAD)
        partnered = resident & resident[:,np.arange(n) ^ 1] & (self.infostats_pop_puoliso[:,:n] > 0)
        out = {}
        pw = self.get_pop_weights(np.flatnonzero(rows))[:,:n].astype(float)
        for nimi,ryhma in (('ulk',imm),('suom',~imm)):
            asuu = np.sum((resident & ryhma[None,:])[rows]*pw)
            pari = (partnered & ryhma[None,:])[rows]*pw
            out[nimi+'_parisuhteessa'] = pari.sum()/max(1,asuu)
            out[nimi+'_puoliso_ulk'] = np.sum(pari*imm_partner[None,:])/max(1,pari.sum())
        return out

    def add_initial_state_v12(self,n: int,emp: int,p_tila: int,g: int,p_g: int,puoliso: int = 0,t0: int = 0,age: float = None) -> None:
        '''
        Lähtötilan kirjaus episodin alkuriville t0 (kantaväestö 18 v eli t0=0, maahanmuuttajat saapumisikä):
        tilajakauma, elossa olevat, parisuhde ja väestötaulukko.
        Tulot ja muut askeleen tiedot syntyvät vasta askeleesta, joten ne jäävät riville t0 nolliksi.
        '''
        for tila,ryhma,k in ((emp,g,n),(p_tila,p_g,n+1)):
            self.empstate[t0,tila] += 1
            self.gempstate[t0,tila,ryhma] += 1
            if tila != 15:
                self.alive[t0] += 1
                self.galive[t0,ryhma] += 1
                self.infostats_puoliso[t0,tila] += puoliso
            self.popempstate[t0,k] = tila
            self.popstartage[k] = self.min_age+t0*self.timestep if age is None else age
            if t0 > 0 and tila != 15:
                self.stat_immigrated[t0] += 1
            if self.save_pop:
                self.infostats_pop_puoliso[t0,k] = puoliso

    def add_v12(self,n,act,r,state,newstate,q=None,debug=False,plot=False,aveV=None,pred_r=None):

        emp,_,_,_,_,a,_,_,_,_,_,\
            _,_,_,_,_,_,_,_,_,_,_,\
            _,_,_,_,_,puoliso_vanha,p_tila_vanha,_,_,\
            _,_,_,_,_,_,_,_,_,_,\
            _,_,_,_,_,_,_,_,_,_,\
            _,_,_,_,_,_,_,_,_,_,_,_,\
            _,_,_,_,_,_,_,_\
            =self.env.unwrapped.states.state_decode(state) # current employment state
            
        newemp,g,p_g,newpen,newsal,a2,tis,te_maksussa,pink,toe,toek,\
            ura,bu,wr,upr,uw,uwr,pr,pr2,c3,c7,c18,\
            unemp_left,aa,toe58,ove,jasen,puoliso,p_tila,p_w,p_newpen,\
            p_wr,p_te_maksussa,p_nw,p_bu,p_unemp_benefit_left,p_unemp_after_ra,p_uw,p_uwr,p_aa,p_toe58,\
            p_toe,p_toekesto,p_ura,p_tis,p_pink,p_ove,kansanelake,p_kansanelake,paidpens,p_paidpens,\
            nw,old_pw,s_old_pw,wbasis,s_wbasis,m_lleft,s_lleft,m_ud,s_ud,\
            time_to_marriage,time_to_divorce,until_birth,\
            main_until_student,spouse_until_student,main_until_outsider,spouse_until_outsider,main_karenssi,spouse_karenssi,\
            main_hc,p_hc\
            =self.env.unwrapped.states.state_decode(newstate)
        pt_act,s_pt_act = q['omat_pt_act'],q['puoliso_pt_act'] # tuntivalinta ei ole tilassa

        # työsuhde-lippu: äitiysvapaa (5), sairausloma (14) ja isyysvapaa (6) ilman työsuhdetta kirjataan tilastoissa tiloiksi 16, 17 ja 19
        envu = self.env.unwrapped
        if hasattr(envu.states,'decode_tyosuhde'):
            m_ts,s_ts = envu.states.decode_tyosuhde(state)
            emp,p_tila_vanha = envu.stats_state(int(emp),m_ts),envu.stats_state(int(p_tila_vanha),s_ts)
            m_ts,s_ts = envu.states.decode_tyosuhde(newstate)
            newemp,p_tila = envu.stats_state(int(newemp),m_ts),envu.stats_state(int(p_tila),s_ts)

        t=round((a2-self.min_age)*self.inv_timestep)#-1
        if a2>a and newemp>=0: # new state is not reset (age2>age) 
            if a2>self.min_retirementage:
                if newemp==3:
                    newemp=2
                if p_tila==3:
                    p_tila=2
            # edellinen tila samalla luokittelulla, muuten jokainen neljännes näkyisi siirtymänä 3->2
            if a>self.min_retirementage:
                if emp==3:
                    emp=2
                if p_tila_vanha==3:
                    p_tila_vanha=2

            #if newemp==12 and act[0]>0: # töissä oleva opiskelija
            #    newemp=16
            #if p_tila==12 and act[1]>0: # töissä oleva opiskelija
            #    p_tila=16

            # episodin ensimmäinen askel: kirjataan myös lähtötila (reset) alkuiän riville (kantaväestö t=0),
            # muuten rivi jää nollaksi ja kaikki näyttävät aloittavan tilasta 0
            if n != getattr(self,'_episode_n',-1):
                self._episode_n = n
                t0 = int(round((a-self.min_age)*self.inv_timestep))
                self.add_initial_state_v12(n,int(emp),int(p_tila_vanha),int(g),int(p_g),puoliso = int(puoliso_vanha),t0 = t0,age = float(a))
                if q is not None:
                    # henkilökohtainen tausta (seka-pareissa puolisot eroavat); vanhoissa tiedoissa vain kotitalouden lippu
                    self.popimmigrant[n] = int(q.get('omat_ulkomaalaistausta',q.get('immigrant',0)))
                    self.popimmigrant[n+1] = int(q.get('puoliso_ulkomaalaistausta',q.get('immigrant',0)))

            # muuttoliike; ulkomailla asuvat (tila 18) eivät kuulu elossa oleviin
            if q is not None and self.n_states > self.ABROAD:
                self.add_abroad_v12(n,t,float(a2),int(emp),int(newemp),n,'omat_',q)
                self.add_abroad_v12(n,t,float(a2),int(p_tila_vanha),int(p_tila),n+1,'puoliso_',q)

            self.empstate[t,newemp] += 1
            self.empstate[t,p_tila] += 1
            if newemp == self.ABROAD and q is not None:
                self.add_taxes(t,q,newemp,n,g,person='omat_') # ulkomaille maksettu eläke ja sen verot summiin
            if newemp not in (15,self.ABROAD):
                self.alive[t] += 1
                self.galive[t,g] += 1
                #self.pop_alive[t,n] = 1
                self.infostats_kassanjasen[t] += jasen
                self.actions[t,newemp,act[0]] += 1
                self.salaries_emp[t,newemp] += newsal
                self.infostats_pinkslip[t,newemp] += pink
                self.stat_toe[t,newemp] += toe
                self.infostats_toe[t] += toe
                if self.save_pop:
                    self.pop_actions[t,n] = act[0]
                    self.infostats_pop_toe[t,n] = toe
                    self.infostats_pop_pinkslip[t,n] = pink
                    self.infostats_pop_pension[t,n] = newpen
                    self.infostats_pop_wage_reduction[t,n] = wr
                    self.infostats_unempwagebasis[t,n] = uw
                    self.infostats_unempwagebasis_acc[t,n] = uwr
                    self.stat_unemp_len[t,n] = tis
                    self.popunemprightleft[t,n] = -self.env.unwrapped.unempright_left(newemp,tis,bu,a2,ura)
                    self.popunemprightused[t,n] = bu
                    self.infostats_pop_pt_act[t,n] = pt_act
                    self.infostats_pop_puoliso[t,n] = puoliso
                    self.infostats_lleft[t,n] = m_lleft
                    self.infostats_pop_prefnoise[t,n] = pr

                self.stat_pension[t,newemp] += newpen
                self.stat_paidpension[t,newemp] += paidpens
                self.stat_unemp_after_ra[t,newemp] += upr
                self.stat_wage_reduction[t,newemp] += wr
                self.stat_wage_reduction_g[t,newemp,g] += wr
                self.infostats_pt_act[t,newemp,g,pt_act] += 1
                self.infostats_ove[t,newemp] += ove
                self.infostats_ove_g[t,newemp,g] += ove
                self.infostats_puoliso[t,newemp] += puoliso
                self.infostats_humancapital[t] += main_hc
                if c18>0 and puoliso<1 and p_tila == 15: # mies yksinhuoltaja, jos puoliso kuollut
                    self.infostats_yksinhuoltaja[t] += 1
                    self.infostats_lapsiperheita[t] += 1
                elif c18>0 and puoliso>0:
                    self.infostats_lapsiperheita[t] += 1

                if q is not None:
                    self.add_taxes(t,q,newemp,n,g,person='omat_')
                
            if p_tila == self.ABROAD and q is not None:
                self.add_taxes(t,q,p_tila,n+1,p_g,person='puoliso_') # ulkomaille maksettu eläke ja sen verot summiin
            if p_tila not in (15,self.ABROAD):
                self.alive[t] += 1
                self.galive[t,p_g] += 1
                #self.pop_alive[t,n+1] = 1
                self.infostats_kassanjasen[t] += jasen
                self.actions[t,p_tila,act[1]] += 1
                self.salaries_emp[t,p_tila] += p_w
                self.infostats_pinkslip[t,p_tila] += p_pink
                self.stat_toe[t,p_tila] += p_toe
                self.infostats_toe[t] += p_toe
                if self.save_pop:
                    self.pop_actions[t,n+1] = act[1]
                    self.infostats_pop_toe[t,n+1] = p_toe
                    self.infostats_pop_pinkslip[t,n+1] = p_pink
                    self.infostats_pop_pension[t,n+1] = p_newpen
                    self.infostats_pop_wage_reduction[t,n+1] = p_wr
                    self.infostats_unempwagebasis[t,n+1] = p_uw
                    self.infostats_unempwagebasis_acc[t,n+1] = p_uwr
                    self.stat_unemp_len[t,n+1] = p_tis
                    self.popunemprightleft[t,n+1] = -self.env.unwrapped.unempright_left(p_tila,p_tis,p_bu,a2,p_ura)
                    self.popunemprightused[t,n+1] = p_bu
                    self.infostats_pop_pt_act[t,n+1] = s_pt_act
                    self.infostats_pop_puoliso[t,n+1] = puoliso
                    self.infostats_lleft[t,n+1] = s_lleft
                    self.infostats_pop_prefnoise[t,n+1] = pr2

                self.stat_pension[t,p_tila] += p_newpen
                self.stat_paidpension[t,p_tila] += p_paidpens
                self.stat_unemp_after_ra[t,p_tila] += p_unemp_after_ra
                self.stat_wage_reduction[t,p_tila] += p_wr
                self.stat_wage_reduction_g[t,p_tila,p_g] += p_wr
                self.infostats_pt_act[t,p_tila,p_g,s_pt_act] += 1
                self.infostats_ove[t,p_tila] += p_ove
                self.infostats_ove_g[t,p_tila,p_g] += p_ove
                self.infostats_puoliso[t,p_tila] += puoliso
                self.infostats_humancapital[t] += p_hc
                if c18>0 and puoliso<1:
                    self.infostats_yksinhuoltaja[t] += 1
                    self.infostats_lapsiperheita[t] += 1
                elif c18>0 and newemp==15:
                    self.infostats_lapsiperheita[t] += 1

                if q is not None:
                    self.add_taxes(t,q,p_tila,n+1,p_g,person='puoliso_')
                
            self.rewstate[t,newemp] += r
            self.rewstate[t,p_tila] += r
            
            self.emp_htv[t,g,newemp] += self.parttime_actions[newemp,pt_act]
            self.emp_htv[t,p_g,p_tila] += self.parttime_actions[p_tila,s_pt_act]

            # spouse is a first-class citizen
            self.time_in_state[t,newemp] += tis
            self.time_in_state[t,p_tila] += p_tis
            self.gempstate[t,newemp,g] += 1
            self.gempstate[t,p_tila,p_g] += 1
            self.stat_tyoura[t,newemp] += ura
            self.stat_tyoura[t,p_tila] += p_ura
            #self.infostats_pop_wage[t,n] = newsal
            #self.infostats_pop_wage[t,n+1] = p_w
            self.poprewstate[t,n] = r
            self.poprewstate[t,n+1] = r
            self.popempstate[t,n] = newemp
            self.popempstate[t,n+1] = p_tila
            if self.save_pop:
                self.infostats_group[n,0] = int(g)
                self.infostats_group[n+1,0] = int(p_g)

                self.infostats_pop_children_under3[t,[n,n+1]] = c3
                self.infostats_pop_children_under7[t,[n,n+1]] = c7
                self.infostats_pop_children_under18[t,[n,n+1]] = c18

            # for both parents
            self.infostats_children_under3[t,newemp] += c3
            self.infostats_children_under7[t,newemp] += c7
            self.infostats_children_under18[t,newemp] += c18
            self.infostats_children_under3[t,p_tila] += c3
            self.infostats_children_under7[t,p_tila] += c7
            self.infostats_children_under18[t,p_tila] += c18

            if aveV is not None:
                self.aveV[t,n] = aveV

            if not emp==newemp:
                self.siirtyneet[t,emp] += 1
                self.siirtyneet_det[t,emp,newemp] += 1
            else:
                self.pysyneet[t,emp] += 1
                
            if not p_tila_vanha==p_tila:
                self.siirtyneet[t,p_tila_vanha] += 1
                self.siirtyneet_det[t,p_tila_vanha,p_tila] += 1
            else:
                self.pysyneet[t,p_tila_vanha] += 1
                
        elif newemp<0:
            self.deceiced[t] += 1                                                                                                                    
            
    def add_v101(self,n,act,r,state,newstate,q=None,debug=False,plot=False,aveV=None,pred_r=None):

        emp,_,_,a,_,_=self.env.state_decode(state) # current employment state
        newemp,newpen,newsal,a2,next_wage,savings=self.env.state_decode(newstate)
        g=0
        bu=0
        ove=0
        jasen=0
        
        if q is not None:
            mod_sav_action=q['mod_sav_action']
        else:
            mod_sav_action=a[1]

        t=round((a2-self.min_age)*self.inv_timestep)
        if a2>a and newemp>=0: # new state is not reset (age2>age)
            self.empstate[t,newemp] += 1
            self.alive[t] += 1
            self.rewstate[t,newemp] += r
            self.infostats_tulot_netto[t] += q['netto'] # already at annual level
            self.infostats_poptulot_netto[t,n] = q['netto']

            self.poprewstate[t,n] = r
            self.popempstate[t,n] = newemp
            #self.salaries[t,n] = newsal
            self.salaries_emp[t,newemp] += newsal
            #self.time_in_state[t,newemp] += tis
            self.infostats_equivalent_income[t] += q['eq']
            if self.save_pop:
                self.infostats_pop_wage[t,n] = newsal
                self.infostats_pop_pension[t,n] = newpen
                self.pop_actions[t,n] = act[1]
            if self.dynprog and pred_r is not None:
                self.pop_predrew[t,n] = pred_r

            self.infostats_savings[t,n] = savings*self.timestep # scale it correctly
            self.actions[t,newemp,act[0]] += 1
            self.sav_actions[t,n] = mod_sav_action

            if aveV is not None:
                self.aveV[t,n] = aveV

            if not emp==newemp:
                self.siirtyneet[t,emp] += 1
                self.siirtyneet_det[t,emp,newemp] += 1
            else:
                self.pysyneet[t,emp] += 1
        elif newemp<0:
            self.deceiced[t] += 1        
            

    def add_v104(self,n,act,r,state,newstate,q=None,debug=False,plot=False,aveV=None,pred_r=None):

        emp,_,_,_,a,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,p_tila_vanha,_,_,_,_,_,_,_,_,_,\
            _,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_=self.env.state_decode(state) # current employment state
        newemp,g,newpen,newsal,a2,tis,paidpens,pink,toe,toek,ura,bu,wr,upr,uw,uwr,pr,\
            c3,c7,c18,unemp_left,aa,toe58,ove,jasen,puoliso,p_tila,p_g,p_w,\
            p_newpen,p_wr,p_paidpens,p_nw,p_bu,p_unemp_benefit_left,\
            p_unemp_after_ra,p_uw,p_uwr,p_aa,p_toe58,p_toe,p_toekesto,p_ura,p_tis,p_pink,p_ove,\
            kansanelake,p_kansanelake,te_maksussa,p_te_maksussa,\
            nw,savings,p_savings\
            =self.env.state_decode(newstate)

        t=round((a2-self.min_age)*self.inv_timestep)#-1
        if a2>a and newemp>=0: # new state is not reset (age2>age) # FIXME: tässä newemp>0
            if a2>self.min_retirementage:
                if newemp==3:
                    newemp=2
                if p_tila==3:
                    p_tila=2
            # edellinen tila samalla luokittelulla, muuten jokainen neljännes näkyisi siirtymänä 3->2
            if a>self.min_retirementage:
                if emp==3:
                    emp=2
                if p_tila_vanha==3:
                    p_tila_vanha=2
                    
            if q is not None:
                mod_sav_action=q['mod_sav_action']
                mod_p_sav_action=q['mod_p_sav_action']
            else:
                mod_sav_action=a[2]
                mod_p_sav_action=a[3]
                    
            self.empstate[t,newemp] += 1
            self.empstate[t,p_tila] += 1
            if newemp<15:
                self.alive[t] += 1
                self.galive[t,g] += 1
                #self.pop_alive[t,n] = 1
                self.infostats_kassanjasen[t] += jasen
                self.actions[t,newemp,act[0]] += 1
                self.salaries_emp[t,newemp] += newsal
                self.infostats_pinkslip[t,newemp] += pink
                self.stat_toe[t,newemp] += toe
                self.infostats_toe[t] += toe
                if self.save_pop:
                    self.pop_actions[t,n] = act[0]
                    self.infostats_pop_toe[t,n] = toe
                    self.infostats_pop_pinkslip[t,n] = pink
                    self.infostats_pop_pension[t,n] = newpen
                    self.infostats_unempwagebasis[t,n] = uw
                    self.infostats_unempwagebasis_acc[t,n] = uwr
                    self.stat_unemp_len[t,n] = tis
                self.stat_pension[t,newemp] += newpen
                self.stat_paidpension[t,newemp] += paidpens
                self.stat_unemp_after_ra[t,newemp] += upr
                self.stat_wage_reduction[t,newemp] += wr
                self.stat_wage_reduction_g[t,newemp,g] += wr
                if q is not None:
                    self.add_taxes(t,q,newemp,n,g,person='omat_')
                self.infostats_savings[t,n] = savings
                self.sav_actions[t,n] = mod_sav_action
                
            if p_tila<15:
                self.alive[t] += 1
                self.galive[t,p_g] += 1
                #self.pop_alive[t,n+1] = 1
                self.infostats_kassanjasen[t] += jasen
                self.actions[t,newemp,act[1]] += 1
                self.salaries_emp[t,p_tila] += p_w
                self.infostats_pinkslip[t,p_tila] += p_pink
                self.stat_toe[t,p_tila] += p_toe
                self.infostats_toe[t] += p_toe
                if self.save_pop:
                    self.pop_actions[t,n+1] = act[1]
                    self.infostats_pop_toe[t,n+1] = p_toe
                    self.infostats_pop_pinkslip[t,n+1] = p_pink
                    self.infostats_pop_pension[t,n+1] = p_newpen
                    self.infostats_unempwagebasis[t,n+1] = p_uw
                    self.infostats_unempwagebasis_acc[t,n+1] = p_uwr
                    self.stat_unemp_len[t,n+1] = p_tis
                self.stat_pension[t,p_tila] += p_newpen
                self.stat_paidpension[t,p_tila] += p_paidpens
                self.stat_unemp_after_ra[t,p_tila] += p_unemp_after_ra
                self.stat_wage_reduction[t,p_tila] += p_wr
                self.stat_wage_reduction_g[t,p_tila,p_g] += p_wr
                if q is not None:
                    self.add_taxes(t,q,p_tila,n+1,p_g,person='puoliso_')
                self.infostats_savings[t,n+1] = p_savings
                self.sav_actions[t,n+1] = mod_p_sav_action
                
            self.rewstate[t,newemp] += r
            self.rewstate[t,p_tila] += r
            
            self.poprewstate[t,n] = r
            self.poprewstate[t,n+1] = r
            
            # spouse is a first-class citizen
            self.infostats_puoliso[t,n] = puoliso
            self.infostats_puoliso[t,n+1] = puoliso
            self.popempstate[t,n] = newemp
            self.popempstate[t,n+1] = p_tila
            self.time_in_state[t,newemp] += tis
            self.time_in_state[t,p_tila] += p_tis
            self.gempstate[t,newemp,g] += 1
            self.gempstate[t,p_tila,p_g] += 1
            self.stat_tyoura[t,newemp] += ura
            self.stat_tyoura[t,p_tila] += p_ura
            self.popunemprightleft[t,n] = -self.env.unempright_left(newemp,tis,bu,a2,ura)
            self.popunemprightleft[t,n+1] = -self.env.unempright_left(p_tila,p_tis,p_bu,a2,p_ura)
            self.popunemprightused[t,n] = bu
            self.popunemprightused[t,n+1] = p_bu
            self.infostats_group[n,0] = int(g)
            self.infostats_group[n+1,0] = int(p_g)
            self.infostats_ove[t,newemp] += ove
            self.infostats_ove[t,p_tila] += p_ove
            self.infostats_ove_g[t,newemp,g,] += ove
            self.infostats_ove_g[t,p_tila,p_g] += p_ove
            #self.infostats_pop_wage[t,n] = newsal
            #self.infostats_pop_wage[t,n+1] = p_w
            if self.save_pop:
                self.infostats_pop_children_under3[t,[n,n+1]] = c3
                self.infostats_pop_children_under7[t,[n,n+1]] = c7
                self.infostats_pop_children_under18[t,[n,n+1]] = c18

            self.infostats_children_under3[t,newemp] += c3
            self.infostats_children_under7[t,newemp] += c7
            self.infostats_children_under18[t,newemp] += c18
            if aveV is not None:
                self.aveV[t,n] = aveV

            if not emp==newemp:
                self.siirtyneet[t,emp] += 1
                self.siirtyneet_det[t,emp,newemp] += 1
            else:
                self.pysyneet[t,emp] += 1
                
            if not p_tila_vanha==p_tila:
                self.siirtyneet[t,p_tila_vanha] += 1
                self.siirtyneet_det[t,p_tila_vanha,p_tila] += 1
            else:
                self.pysyneet[t,p_tila_vanha] += 1
        elif newemp<0:
            self.deceiced[t] += 1 
      
    @staticmethod
    def weighted_mean(x1,n1,x2,n2):
        '''
        Kahden keskiarvon yhdistelmä havaintomäärillä n1, n2 painottaen; tyhjissä soluissa 0
        '''
        return (x1*n1+x2*n2)/np.maximum(1,n1+n2)

    def scale_sim(self):
        '''
        Scale results as needed after single_sim
        '''
        self.stat_tyoura=self.stat_tyoura/np.maximum(1,self.empstate)
        self.time_in_state=self.time_in_state/np.maximum(1,self.empstate)
        self.stat_wage_reduction=self.stat_wage_reduction/np.maximum(1,self.empstate)
        #self.infostats_ove=self.infostats_ove/np.maximum(1,self.empstate)
        self.stat_unemp_after_ra=self.stat_unemp_after_ra/np.maximum(1,self.empstate)
        self.stat_paidpension=self.stat_paidpension/np.maximum(1,self.empstate)
        #self.infostats_pinkslip=self.infostats_pinkslip
        self.stat_pension=self.stat_pension/np.maximum(1,self.empstate)
        self.salaries_emp=self.salaries_emp/np.maximum(1,self.empstate)
        
        self.stat_wage_reduction_g=self.stat_wage_reduction_g/np.maximum(1,self.gempstate)
        self.infostats_ove_g=self.infostats_ove_g/np.maximum(1,self.gempstate)

        self.update_reward_stats()

    def rescale_sim_with_procs(self,procs):
        '''
        Viimeistele usean prosessin yhdistetyt tulokset. append_episodestat() yhdistää keskiarvot
        jo painotettuina, joten prosessien määrällä ei enää jaeta (procs säilytetty yhteensopivuuden vuoksi).
        '''
        self.gini_coef = self.comp_gini()
        self.update_reward_stats()

    def update_reward_stats(self):
        r=self.comp_presentvalue()
        self.initial_reward = np.mean(r[1,:]) # rivi 0 (18,0 v) ei ole tallennettu
        self.average_discounted_reward = self.comp_total_reward(discounted=True)
        self.average_undiscounted_reward = self.comp_total_reward(discounted=False)
        #print('disco reward: {} undiscounted reward: {}'.format(self.average_discounted_reward,self.average_undiscounted_reward))
        self.rewards_computed = True
        
    def get_initial_reward(self,recomp=False):
        if recomp or not self.rewards_computed:
            self.update_reward_stats()

        return self.initial_reward

    def get_reward(self,recomp=False):
        if recomp or not self.rewards_computed or self.average_discounted_reward is None or self.average_undiscounted_reward is None:
            self.update_reward_stats()

        return self.average_discounted_reward,self.average_undiscounted_reward

    def get_reward_trajectory(self):
        '''
        Palauta keskimääräinen rewardin kehitys ajan mukana
        '''
        r=self.comp_presentvalue()
        return np.mean(r,axis=1)

    def set_datetime(self):
        now = datetime.now() # current date and time

        self.date_time = now.strftime("%Y-%m-%d, %H:%M:%S")

    def set_run_info(self,algorithm=None,runner=None,model=None):
        '''
        Simulointiajon tiedot, jotka tallennetaan tulostiedostoon (save_sim) ja näytetään plot_resultsissa:
        algorithm = RL-algoritmi (esim. 'ppo', 'acktr'), runner = runneri ja kirjasto (esim. 'SBX (runner_sbx,
        sbx-rl 0.28.0, jax 0.11.2)'), model = simuloinnissa käytetty mallitiedosto.
        '''
        self.rl_algorithm = None if algorithm is None else str(algorithm)
        self.rl_runner = None if runner is None else str(runner)
        self.rl_model = None if model is None else str(model)

    def run_info_text(self) -> str:
        '''Ajon tiedot yhtenä rivinä; vanhoissa tulostiedostoissa tietoja ei ole.'''
        tuntematon = 'ei tiedossa'
        alg = getattr(self,'rl_algorithm',None) or tuntematon
        run = getattr(self,'rl_runner',None) or tuntematon
        txt = f'algoritmi {alg}, runneri {run}'
        if getattr(self,'rl_model',None):
            txt += f', malli {self.rl_model}'
        return txt

    @simuloiduin_painoin
    def save_sim(self,filename):
        '''
        Save simulation results
        '''
        
        f = h5py.File(filename, 'w')
        ftype='float64'
        _ = f.create_dataset('version', data=self.version, dtype = np.int64)
        dt = h5py.special_dtype(vlen=str)
        _ = f.create_dataset('date_time', data=self.date_time, dtype = dt)
        for nimi in ('rl_algorithm','rl_runner','rl_model'): # ajon tiedot (set_run_info)
            arvo = getattr(self,nimi,None)
            if arvo is not None:
                _ = f.create_dataset(nimi, data=arvo, dtype = dt)
        _ = f.create_dataset('save_pop', data=self.save_pop, dtype = bool)
        
        #_ = f.create_dataset('date', data=self.date, dtype=dtype.str)
        _ = f.create_dataset('n_pop', data=self.n_pop, dtype = np.int64)
        _ = f.create_dataset('empstate', data=self.empstate, dtype = np.int64,compression="gzip", compression_opts=9)
        _ = f.create_dataset('emp_htv', data=self.emp_htv, dtype = float,compression="gzip", compression_opts=9)
        _ = f.create_dataset('gempstate', data=self.gempstate, dtype = np.int64,compression="gzip", compression_opts=9)
        _ = f.create_dataset('deceiced', data=self.deceiced, dtype = np.int64,compression="gzip", compression_opts=9)
        _ = f.create_dataset('rewstate', data=self.rewstate, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('salaries_emp', data=self.salaries_emp, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('alive', data=self.alive, dtype = np.int64,compression="gzip", compression_opts=9)
        _ = f.create_dataset('galive', data=self.galive, dtype = np.int64,compression="gzip", compression_opts=9)
        _ = f.create_dataset('siirtyneet', data=self.siirtyneet, dtype = np.int64,compression="gzip", compression_opts=9)
        _ = f.create_dataset('siirtyneet_det', data=self.siirtyneet_det, dtype = np.int64,compression="gzip", compression_opts=9)
        _ = f.create_dataset('pysyneet', data=self.pysyneet, dtype = np.int64,compression="gzip", compression_opts=9)
        if self.dynprog:
            _ = f.create_dataset('aveV', data=self.aveV, dtype=ftype,compression="gzip", compression_opts=9)
            _ = f.create_dataset('pop_predrew', data=self.pop_predrew, dtype=ftype,compression="gzip", compression_opts=9)

        _ = f.create_dataset('time_in_state', data=self.time_in_state, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('stat_tyoura', data=self.stat_tyoura, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('stat_toe', data=self.stat_toe, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('stat_pension', data=self.stat_pension, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('stat_paidpension', data=self.stat_paidpension, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('popempstate', data=self.popempstate, dtype = np.int8,compression="gzip", compression_opts=9)
        _ = f.create_dataset('popstartage', data=self.popstartage, dtype = np.float32,compression="gzip", compression_opts=9)
        _ = f.create_dataset('popemigrated', data=self.popemigrated, dtype = np.float32,compression="gzip", compression_opts=9)
        _ = f.create_dataset('popimmigrant', data=self.popimmigrant, dtype = np.int8,compression="gzip", compression_opts=9)
        for key in self.MIGRATION_STATS:
            _ = f.create_dataset(key, data=getattr(self,key), dtype = float,compression="gzip", compression_opts=9)
        _ = f.create_dataset('stat_wage_reduction', data=self.stat_wage_reduction, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('stat_wage_reduction_g', data=self.stat_wage_reduction_g, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_taxes', data=self.infostats_taxes, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_taxes_group', data=self.infostats_taxes_group, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_wagetaxes', data=self.infostats_wagetaxes, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_wagetaxes_group', data=self.infostats_wagetaxes_group, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_taxes_distrib', data=self.infostats_taxes_distrib, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_etuustulo', data=self.infostats_etuustulo, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_etuustulo_group', data=self.infostats_etuustulo_group, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_perustulo', data=self.infostats_perustulo, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_palkkatulo', data=self.infostats_palkkatulo, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_palkkatulo_emp', data=self.infostats_palkkatulo_emp, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_palkkatulo_eielakkeella', data=self.infostats_palkkatulo_eielakkeella, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_palkkatulo_group', data=self.infostats_palkkatulo_group, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_tyotpvraha', data=self.infostats_tyotpvraha, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_tyotpvraha_group', data=self.infostats_tyotpvraha_group, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_ansiopvraha', data=self.infostats_ansiopvraha, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_ansiopvraha_group', data=self.infostats_ansiopvraha_group, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_peruspvraha', data=self.infostats_peruspvraha, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_peruspvraha_group', data=self.infostats_peruspvraha_group, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_asumistuki', data=self.infostats_asumistuki, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_asumistuki_group', data=self.infostats_asumistuki_group, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_valtionvero', data=self.infostats_valtionvero, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_valtionvero_group', data=self.infostats_valtionvero_group, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_kunnallisvero', data=self.infostats_kunnallisvero, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_kunnallisvero_group', data=self.infostats_kunnallisvero_group, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_valtionvero_distrib', data=self.infostats_valtionvero_distrib, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_kunnallisvero_distrib', data=self.infostats_kunnallisvero_distrib, dtype=ftype)
        _ = f.create_dataset('infostats_ptel', data=self.infostats_ptel, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_ptel_group', data=self.infostats_ptel_group, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_tyotvakmaksu', data=self.infostats_tyotvakmaksu, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_tyotvakmaksu_group', data=self.infostats_tyotvakmaksu_group, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_tyoelake', data=self.infostats_tyoelake, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_tyoelake_group', data=self.infostats_tyoelake_group, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_tkelake', data=self.infostats_tkelake, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_tkelake_group', data=self.infostats_tkelake_group, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_oveelake', data=self.infostats_oveelake, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_oveelake_group', data=self.infostats_oveelake_group, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_veelake', data=self.infostats_veelake, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_veelake_group', data=self.infostats_veelake_group, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_kansanelake', data=self.infostats_kansanelake, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_kansanelake_group', data=self.infostats_kansanelake_group, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_kokoelake', data=self.infostats_kokoelake, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_kokoelake_group', data=self.infostats_kokoelake_group, dtype=ftype,compression="gzip", compression_opts=9)
        #_ = f.create_dataset('infostats_takuuelake', data=self.infostats_takuuelake, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_elatustuki', data=self.infostats_elatustuki, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_lapsilisa', data=self.infostats_lapsilisa, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_opintotuki', data=self.infostats_opintotuki, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_opintotuki_group', data=self.infostats_opintotuki_group, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_isyyspaivaraha', data=self.infostats_isyyspaivaraha, dtype=ftype)
        _ = f.create_dataset('infostats_aitiyspaivaraha', data=self.infostats_aitiyspaivaraha, dtype=ftype)
        _ = f.create_dataset('infostats_lapsilisa_group', data=self.infostats_lapsilisa_group, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_elatustuki_group', data=self.infostats_elatustuki_group, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_isyyspaivaraha_group', data=self.infostats_isyyspaivaraha_group, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_aitiyspaivaraha_group', data=self.infostats_aitiyspaivaraha_group, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_kotihoidontuki', data=self.infostats_kotihoidontuki, dtype=ftype)
        _ = f.create_dataset('infostats_kotihoidontuki_group', data=self.infostats_kotihoidontuki_group, dtype=ftype)
        _ = f.create_dataset('infostats_sairauspaivaraha', data=self.infostats_sairauspaivaraha, dtype=ftype)
        _ = f.create_dataset('infostats_sairauspaivaraha_group', data=self.infostats_sairauspaivaraha_group, dtype=ftype)
        _ = f.create_dataset('infostats_toimeentulotuki', data=self.infostats_toimeentulotuki, dtype=ftype)
        _ = f.create_dataset('infostats_toimeentulotuki_group', data=self.infostats_toimeentulotuki_group, dtype=ftype)
        _ = f.create_dataset('infostats_tulot_netto', data=self.infostats_tulot_netto, dtype=ftype)
        _ = f.create_dataset('infostats_tulot_netto_group', data=self.infostats_tulot_netto_group, dtype=ftype)
        _ = f.create_dataset('infostats_tulot_netto_emp', data=self.infostats_tulot_netto_emp, dtype=ftype)
        _ = f.create_dataset('poprewstate', data=self.poprewstate, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_pinkslip', data=self.infostats_pinkslip, dtype=int)
        _ = f.create_dataset('infostats_tyelpremium', data=self.infostats_tyelpremium, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_tyelpremium_group', data=self.infostats_tyelpremium_group, dtype=ftype,compression="gzip", compression_opts=9)

        if self.save_pop:
            _ = f.create_dataset('infostats_pop_wage_reduction', data=self.infostats_pop_wage_reduction, dtype=ftype,compression="gzip", compression_opts=9)
            _ = f.create_dataset('infostats_pop_pinkslip', data=self.infostats_pop_pinkslip, dtype = np.int8)
            _ = f.create_dataset('infostats_pop_pension', data=self.infostats_pop_pension, dtype=ftype,compression="gzip", compression_opts=9)
            _ = f.create_dataset('infostats_paid_tyel_pension', data=self.infostats_paid_tyel_pension, dtype=ftype,compression="gzip", compression_opts=9)
            _ = f.create_dataset('infostats_pop_paidpension', data=self.infostats_pop_paidpension, dtype=ftype,compression="gzip", compression_opts=9)
            _ = f.create_dataset('infostats_pop_kansanelake', data=self.infostats_pop_kansanelake, dtype=ftype,compression="gzip", compression_opts=9)
            _ = f.create_dataset('infostats_pop_takuuelake', data=self.infostats_pop_takuuelake, dtype=ftype,compression="gzip", compression_opts=9)
            _ = f.create_dataset('infostats_pop_tyoelake', data=self.infostats_pop_tyoelake, dtype=ftype,compression="gzip", compression_opts=9)
            _ = f.create_dataset('infostats_pop_tyelpremium', data=self.infostats_pop_tyelpremium, dtype=ftype,compression="gzip", compression_opts=9)
            _ = f.create_dataset('infostats_pop_toe', data=self.infostats_pop_toe, dtype=ftype,compression="gzip", compression_opts=9)
            _ = f.create_dataset('infostats_pop_wage', data=self.infostats_pop_wage, dtype=ftype,compression="gzip", compression_opts=9)
            _ = f.create_dataset('infostats_unempwagebasis', data=self.infostats_unempwagebasis, dtype=ftype,compression="gzip", compression_opts=9)
            _ = f.create_dataset('infostats_unempwagebasis_acc', data=self.infostats_unempwagebasis_acc, dtype=ftype,compression="gzip", compression_opts=9)
            _ = f.create_dataset('stat_unemp_len', data=self.stat_unemp_len, dtype=ftype,compression="gzip", compression_opts=9)
            _ = f.create_dataset('popunemprightleft', data=self.popunemprightleft, dtype=ftype,compression="gzip", compression_opts=9)
            _ = f.create_dataset('popunemprightused', data=self.popunemprightused, dtype=ftype,compression="gzip", compression_opts=9)
            _ = f.create_dataset('infostats_irr_tyel_full', data=self.infostats_irr_tyel_full, dtype=ftype,compression="gzip", compression_opts=9)
            _ = f.create_dataset('infostats_irr_tyel_reduced', data=self.infostats_irr_tyel_reduced, dtype=ftype,compression="gzip", compression_opts=9)
            _ = f.create_dataset('infostats_pop_emtr', data=self.infostats_pop_emtr, dtype=ftype,compression="gzip", compression_opts=9)
            _ = f.create_dataset('infostats_pop_tva', data=self.infostats_pop_tva, dtype=ftype,compression="gzip", compression_opts=9)
            _ = f.create_dataset('infostats_pop_potential_wage', data=self.infostats_pop_potential_wage, dtype=ftype,compression="gzip", compression_opts=9)
            _ = f.create_dataset('infostats_pop_children_under3', data=self.infostats_pop_children_under3, dtype = np.int8,compression="gzip", compression_opts=9)
            _ = f.create_dataset('infostats_pop_children_under7', data=self.infostats_pop_children_under7, dtype = np.int8,compression="gzip", compression_opts=9)
            _ = f.create_dataset('infostats_pop_children_under18', data=self.infostats_pop_children_under18, dtype = np.int8,compression="gzip", compression_opts=9)
            _ = f.create_dataset('infostats_pop_pt_act', data=self.infostats_pop_pt_act,  dtype=ftype,compression="gzip", compression_opts=9)
            _ = f.create_dataset('pop_actions', data=self.pop_actions, dtype = np.int8,compression="gzip", compression_opts=9)
            _ = f.create_dataset('stat_pop_diswage5y', data=self.stat_pop_diswage5y,  dtype=ftype,compression="gzip", compression_opts=9)
            if self.version in self.recentmodels:
                _ = f.create_dataset('infostats_lleft', data=self.infostats_lleft,  dtype=ftype,compression="gzip", compression_opts=9)
                _ = f.create_dataset('infostats_pop_prefnoise', data=self.infostats_pop_prefnoise, dtype=np.float32,compression="gzip", compression_opts=9)
            if getattr(self,'infostats_pop_aitiyspaivaraha',None) is not None:
                _ = f.create_dataset('infostats_pop_aitiyspaivaraha', data=self.infostats_pop_aitiyspaivaraha, dtype=np.float32,compression="gzip", compression_opts=9)
            if getattr(self,'infostats_pop_sairauspaivaraha',None) is not None:
                _ = f.create_dataset('infostats_pop_sairauspaivaraha', data=self.infostats_pop_sairauspaivaraha, dtype=np.float32,compression="gzip", compression_opts=9)
            _ = f.create_dataset('infostats_npv0', data=self.infostats_npv0, dtype=ftype,compression="gzip", compression_opts=9)
            _ = f.create_dataset('infostats_pop_puoliso', data=self.infostats_pop_puoliso, dtype=ftype,compression="gzip", compression_opts=9)
            _ = f.create_dataset('infostats_group', data=self.infostats_group, dtype = np.int8,compression="gzip", compression_opts=9)

        _ = f.create_dataset('actions', data=self.actions, dtype = int,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_sairausvakuutus', data=self.infostats_sairausvakuutus, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_sairausvakuutus_group', data=self.infostats_sairausvakuutus_group, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_pvhoitomaksu', data=self.infostats_pvhoitomaksu, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_pvhoitomaksu_group', data=self.infostats_pvhoitomaksu_group, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_ylevero', data=self.infostats_ylevero, dtype=ftype)
        _ = f.create_dataset('infostats_ylevero_group', data=self.infostats_ylevero_group, dtype=ftype)
        _ = f.create_dataset('infostats_ylevero_distrib', data=self.infostats_ylevero_distrib, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_children_under3', data=self.infostats_children_under3, dtype = ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_children_under7', data=self.infostats_children_under7, dtype = ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_children_under18', data=self.infostats_children_under18, dtype = ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_toe', data=self.infostats_toe, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_ove', data=self.infostats_ove, dtype=ftype)
        _ = f.create_dataset('infostats_ove_g', data=self.infostats_ove_g, dtype=ftype)
        _ = f.create_dataset('infostats_kassanjasen', data=self.infostats_kassanjasen, dtype = np.int64)
        _ = f.create_dataset('infostats_poptulot_netto', data=self.infostats_poptulot_netto, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_equivalent_income', data=self.infostats_equivalent_income, dtype=ftype)
        _ = f.create_dataset('infostats_alv', data=self.infostats_alv, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('infostats_alv_group', data=self.infostats_alv_group, dtype=ftype,compression="gzip", compression_opts=9)
        _ = f.create_dataset('stat_unemp_after_ra', data=self.stat_unemp_after_ra, dtype=ftype,compression="gzip", compression_opts=9)
        
        if self.version in self.savings_models:
            _ = f.create_dataset('infostats_savings', data=self.infostats_savings, dtype=ftype,compression="gzip", compression_opts=9)
            _ = f.create_dataset('sav_actions', data=self.sav_actions, dtype=ftype,compression="gzip", compression_opts=9)

        if self.version in self.complexmodels:
            _ = f.create_dataset('infostats_puoliso', data=self.infostats_puoliso,  dtype=ftype,compression="gzip", compression_opts=9)
            _ = f.create_dataset('infostats_yksinhuoltaja', data=self.infostats_yksinhuoltaja,  dtype=ftype,compression="gzip", compression_opts=9)
            _ = f.create_dataset('infostats_lapsiperheita', data=self.infostats_lapsiperheita,  dtype=ftype,compression="gzip", compression_opts=9)
            _ = f.create_dataset('infostats_humancapital', data=self.infostats_humancapital,  dtype=ftype,compression="gzip", compression_opts=9)

        if self.version in self.ptmodels:
            _ = f.create_dataset('infostats_pt_act', data=self.infostats_pt_act,  dtype=int,compression="gzip", compression_opts=9)
        
        _ = f.create_dataset('initial_reward', data=self.initial_reward,  dtype=ftype)
        _ = f.create_dataset('average_discounted_reward', data=self.average_discounted_reward,  dtype=ftype)
        _ = f.create_dataset('average_undiscounted_reward', data=self.average_undiscounted_reward,  dtype=ftype)
        _ = f.create_dataset('rewards_computed', data=self.rewards_computed,  dtype=ftype)
        _ = f.create_dataset('gini_coef', data=self.gini_coef,  dtype=ftype)

        _ = f.create_dataset('params', data=json.dumps(self.params,cls = NpEncoder))

        f.close()

    def save_to_hdf(self,filename,nimi,arr,dtype):
        f = h5py.File(filename, 'w')
        dset = f.create_dataset(nimi, data=arr, dtype=dtype)
        f.close()

    def load_hdf(self,filename,nimi):
        f = h5py.File(filename, 'r')
        val=f[nimi][()]
        f.close()
        return val

    def load_sim(self,filename,n_pop=None,print_pop=False,silent=False):
        self.remove_group_weights()
        f = h5py.File(filename, 'r')

        if 'version' in f.keys():
            self.version=int(f['version'][()])
        else:
            self.version=1

        if 'date_time' in f.keys():
            self.date_time = f['date_time'][()]
        else:
            self.set_datetime()

        if 'date' in f.keys():
            self.date=f['date'][()]
        else:
            self.date=None

        for nimi in ('rl_algorithm','rl_runner','rl_model'): # ajon tiedot; vanhoissa tiedostoissa ei ole
            if nimi in f.keys():
                arvo = f[nimi][()]
                setattr(self,nimi,arvo.decode() if isinstance(arvo,bytes) else str(arvo))
            else:
                setattr(self,nimi,None)
            
        if not silent and not self.silent:
            print(f'Loading results from {filename} version {self.version}')

        if 'max_age' in f.keys():
            self.max_age=f['max_age'][()]
            self.min_age=f['min_age'][()]

        if 'save_pop' in f.keys():
            self.save_pop = f['save_pop'][()]
        else:
            self.save_pop = False

        if 'emp_htv' in f.keys():
            self.emp_htv = f['emp_htv'][()]

        self.empstate=f['empstate'][()]
        self.gempstate=f['gempstate'][()]
        if self.version==12:
            self.n_states = self.empstate.shape[1] # 20; vanhoissa tuloksissa 18, tai 19 maastamuuton kanssa
            self.n_emps = self.n_employment = self.n_states # ympäristön tilamäärä voi poiketa ladatusta tiedostosta
        self.set_state_columns() # ladatun tiedoston version mukaan (v11-tiedostossa ei v12:n tiloja 16, 17, 19)
        self.deceiced=f['deceiced'][()]
        self.rewstate=f['rewstate'][()]
        if 'poprewstate' in f.keys():
            self.poprewstate=f['poprewstate'][()]

        if 'pop_predrew' in f.keys():
            self.pop_predrew=f['pop_predrew'][()]

        self.salaries_emp=f['salaries_emp'][()]
        self.actions=f['actions'][()]

        if 'n_pop' in f.keys():
            self.n_pop=int(f['n_pop'][()])
        else:
            self.n_pop = np.sum(self.empstate[0,:])

        self.alive=f['alive'][()]
        if np.isnan(self.alive[0]):
            self.alive[0]=self.n_pop
        elif self.alive[0]<1:
            self.alive[0]=self.n_pop

        self.galive=f['galive'][()]
        self.siirtyneet=f['siirtyneet'][()]
        self.pysyneet=f['pysyneet'][()]
        if 'aveV' in f.keys():
            self.aveV=f['aveV'][()]
        self.time_in_state=f['time_in_state'][()]
        self.stat_tyoura=f['stat_tyoura'][()]
        self.stat_toe=f['stat_toe'][()]
        self.stat_pension=f['stat_pension'][()]
        self.stat_paidpension=f['stat_paidpension'][()]
        if 'infostats_pop_paidpension' in f.keys():
            self.infostats_pop_paidpension=f['infostats_pop_paidpension'][()]

        self.popempstate=f['popempstate'][()]
        if 'popstartage' in f.keys():
            self.popstartage = f['popstartage'][()]
        else:
            self.popstartage = np.full(self.popempstate.shape[1],self.min_age,dtype = np.float32) # vanha tallennus: kaikki 18-vuotiaasta
        # vanha tallennus: ei muuttoliiketietoja -> nollat
        self.popemigrated = f['popemigrated'][()] if 'popemigrated' in f.keys() else np.zeros(self.popempstate.shape[1],dtype = np.float32)
        self.popimmigrant = f['popimmigrant'][()] if 'popimmigrant' in f.keys() else (self.popstartage > self.min_age).astype(np.int8)
        for key in self.MIGRATION_STATS:
            setattr(self,key,f[key][()] if key in f.keys() else np.zeros((self.popempstate.shape[0],1)))
        self.stat_wage_reduction=f['stat_wage_reduction'][()]

        if 'stat_unemp_len' in f.keys():
            self.stat_unemp_len=f['stat_unemp_len'][()]

        if 'popunemprightleft' in f.keys():
            self.popunemprightleft=f['popunemprightleft'][()]
            self.popunemprightused=f['popunemprightused'][()]

        if 'infostats_wagetaxes' in f.keys():
            self.infostats_wagetaxes=f['infostats_wagetaxes'][()]

        if 'infostats_tyotpvraha'  in f.keys():
            self.infostats_tyotpvraha=f['infostats_tyotpvraha'][()]

        if 'infostats_palkkatulo_emp' in f.keys():
            self.infostats_palkkatulo_emp=f['infostats_palkkatulo_emp'][()]

        if 'infostats_taxes' in f.keys():
            self.infostats_taxes=f['infostats_taxes'][()]
            self.infostats_etuustulo=f['infostats_etuustulo'][()]
            self.infostats_perustulo=f['infostats_perustulo'][()]
            self.infostats_palkkatulo=f['infostats_palkkatulo'][()]
            self.infostats_ansiopvraha=f['infostats_ansiopvraha'][()]
            self.infostats_asumistuki=f['infostats_asumistuki'][()]
            self.infostats_valtionvero=f['infostats_valtionvero'][()]
            self.infostats_kunnallisvero=f['infostats_kunnallisvero'][()]
            self.infostats_ptel=f['infostats_ptel'][()]
            self.infostats_tyotvakmaksu=f['infostats_tyotvakmaksu'][()]
            self.infostats_tyoelake=f['infostats_tyoelake'][()]
            self.infostats_kokoelake=f['infostats_kokoelake'][()]
            self.infostats_opintotuki=f['infostats_opintotuki'][()]
            self.infostats_isyyspaivaraha=f['infostats_isyyspaivaraha'][()]
            self.infostats_aitiyspaivaraha=f['infostats_aitiyspaivaraha'][()]
            self.infostats_kotihoidontuki=f['infostats_kotihoidontuki'][()]
            self.infostats_sairauspaivaraha=f['infostats_sairauspaivaraha'][()]
            self.infostats_toimeentulotuki=f['infostats_toimeentulotuki'][()]
            
        if 'infostats_tkelake' in f.keys():
            self.infostats_tkelake=f['infostats_tkelake'][()]
            self.infostats_oveelake=f['infostats_oveelake'][()]
            self.infostats_veelake=f['infostats_veelake'][()]

        if 'infostats_tulot_netto_emp' in f.keys():
            self.infostats_tulot_netto_emp=f['infostats_tulot_netto_emp'][()]

        if 'infostats_peruspvraha' in f.keys():
            self.infostats_peruspvraha=f['infostats_peruspvraha'][()]

        if 'infostats_kansanelake' in f.keys():
            self.infostats_kansanelake=f['infostats_kansanelake'][()]

        if 'infostats_pt_act' in f.keys():
            self.infostats_pt_act=f['infostats_pt_act'][()]

        #if 'infostats_takuuelake' in f.keys():
        #    self.infostats_takuuelake = f['infostats_takuuelake'][()]

        if 'infostats_lapsilisa' in f.keys():
            self.infostats_lapsilisa=f['infostats_lapsilisa'][()]
            self.infostats_elatustuki=f['infostats_elatustuki'][()]

        # vanhoissa tuloksissa näitä ei ole; None kertoo comp_budgetille, että ryhmäjako puuttuu
        self.infostats_lapsilisa_group = f['infostats_lapsilisa_group'][()] if 'infostats_lapsilisa_group' in f.keys() else None
        self.infostats_elatustuki_group = f['infostats_elatustuki_group'][()] if 'infostats_elatustuki_group' in f.keys() else None
        self.infostats_isyyspaivaraha_group = f['infostats_isyyspaivaraha_group'][()] if 'infostats_isyyspaivaraha_group' in f.keys() else None
        self.infostats_aitiyspaivaraha_group = f['infostats_aitiyspaivaraha_group'][()] if 'infostats_aitiyspaivaraha_group' in f.keys() else None

        if 'spouseactions' in f.keys():
            self.spouseactions=f['spouseactions'][()]
        if 'infostats_etuustulo_group' in f.keys():
            self.infostats_etuustulo_group=f['infostats_etuustulo_group'][()]

        if 'infostats_valtionvero_distrib' in f.keys():
            self.infostats_valtionvero_distrib=f['infostats_valtionvero_distrib'][()]
            self.infostats_kunnallisvero_distrib=f['infostats_kunnallisvero_distrib'][()]

        if 'infostats_taxes_distrib' in f.keys():
            self.infostats_taxes_distrib=f['infostats_taxes_distrib'][()]
            self.infostats_ylevero_distrib=f['infostats_ylevero_distrib'][()]

        if 'infostats_pinkslip' in f.keys():
            self.infostats_pinkslip=f['infostats_pinkslip'][()]

        if 'infostats_pop_pinkslip' in f.keys():
            self.infostats_pop_pinkslip=f['infostats_pop_pinkslip'][()]

        if 'infostats_paid_tyel_pension' in f.keys():
            self.infostats_paid_tyel_pension=f['infostats_paid_tyel_pension'][()]

        if 'infostats_tyelpremium' in f.keys():
            self.infostats_tyelpremium=f['infostats_tyelpremium'][()]

        if 'infostats_pop_children_under3' in f.keys():
            self.infostats_pop_children_under3=f['infostats_pop_children_under3'][()]
            self.infostats_pop_children_under7=f['infostats_pop_children_under7'][()]
            self.infostats_pop_children_under18=f['infostats_pop_children_under18'][()]

        if 'infostats_pop_pt_act' in f.keys():
            self.infostats_pop_pt_act=f['infostats_pop_pt_act'][()]

        if 'infostats_pop_tyelpremium' in f.keys():
            self.infostats_pop_tyelpremium=f['infostats_pop_tyelpremium'][()]

        if 'infostats_pop_tyoelake' in f.keys():
            self.infostats_pop_tyoelake=f['infostats_pop_tyoelake'][()]
            self.infostats_pop_kansanelake=f['infostats_pop_kansanelake'][()]

        if 'infostats_pop_takuuelake' in f.keys():
            self.infostats_pop_takuuelake=f['infostats_pop_takuuelake'][()]

        if 'infostats_npv0' in f.keys():
            self.infostats_npv0=f['infostats_npv0'][()]

        if 'infostats_irr_tyel_full' in f.keys():
            self.infostats_irr_tyel_full=f['infostats_irr_tyel_full'][()]
            self.infostats_irr_tyel_reduced=f['infostats_irr_tyel_reduced'][()]

        if 'infostats_humancapital' in f.keys():
            self.infostats_humancapital=f['infostats_humancapital'][()]

        if 'infostats_group' in f.keys():
            self.infostats_group=f['infostats_group'][()]

        if 'infostats_sairausvakuutus' in f.keys():
            self.infostats_sairausvakuutus=f['infostats_sairausvakuutus'][()]
            self.infostats_pvhoitomaksu=f['infostats_pvhoitomaksu'][()]
            self.infostats_ylevero=f['infostats_ylevero'][()]

        if 'infostats_pop_puoliso' in f.keys():
            self.infostats_pop_puoliso=f['infostats_pop_puoliso'][()]

        if 'stat_wage_reduction_g' in f.keys():
            self.stat_wage_reduction_g=f['stat_wage_reduction_g'][()]

        if 'siirtyneet_det' in f.keys():
            self.siirtyneet_det=f['siirtyneet_det'][()]

        if 'infostats_kassanjasen' in f.keys():
            self.infostats_kassanjasen=f['infostats_kassanjasen'][()]
            
        if 'infostats_pop_wage_reduction' in f.keys():
            self.infostats_pop_wage_reduction=f['infostats_pop_wage_reduction'][()]

        if 'infostats_puoliso' in f.keys():
            self.infostats_puoliso=f['infostats_puoliso'][()]

        if 'infostats_yksinhuoltaja' in f.keys():
            self.infostats_yksinhuoltaja=f['infostats_yksinhuoltaja'][()]
            self.infostats_lapsiperheita=f['infostats_lapsiperheita'][()]

        if 'infostats_ove' in f.keys():
            self.infostats_ove=f['infostats_ove'][()]
        if 'infostats_ove_g' in f.keys():
            self.infostats_ove_g=f['infostats_ove_g'][()]

        if 'infostats_children_under3' in f.keys():
            self.infostats_children_under3=f['infostats_children_under3'][()]
            self.infostats_children_under7=f['infostats_children_under7'][()]
            self.infostats_children_under18=f['infostats_children_under18'][()]

        if 'infostats_unempwagebasis' in f.keys():
            self.infostats_unempwagebasis=f['infostats_unempwagebasis'][()]
            self.infostats_unempwagebasis_acc=f['infostats_unempwagebasis_acc'][()]
            self.infostats_toe=f['infostats_toe'][()]

        if 'infostats_pop_toe' in f.keys():
            self.infostats_pop_toe=f['infostats_pop_toe'][()]

        if 'infostats_palkkatulo_eielakkeella' in f.keys():
            self.infostats_palkkatulo_eielakkeella=f['infostats_palkkatulo_eielakkeella'][()]

        if 'infostats_palkkatulo_group' in f.keys():
            self.infostats_palkkatulo_group=f['infostats_palkkatulo_group'][()]

        if 'infostats_tulot_netto' in f.keys():
            self.infostats_tulot_netto=f['infostats_tulot_netto'][()]

        if 'infostats_poptulot_netto' in f.keys():
            self.infostats_poptulot_netto=f['infostats_poptulot_netto'][()]

        if 'infostats_equivalent_income' in f.keys():
            self.infostats_equivalent_income=f['infostats_equivalent_income'][()]

        if 'infostats_pop_wage' in f.keys():
            self.infostats_pop_wage=f['infostats_pop_wage'][()]

        if 'infostats_pop_pension' in f.keys():
            self.infostats_pop_pension=f['infostats_pop_pension'][()]

        if 'infostats_savings' in f.keys():
            self.infostats_savings=f['infostats_savings'][()]
            self.sav_actions=f['sav_actions'][()]

        if 'infostats_alv' in f.keys():
            self.infostats_alv=f['infostats_alv'][()]
            
        if 'stat_unemp_after_ra' in f.keys():
            self.stat_unemp_after_ra=f['stat_unemp_after_ra'][()]
            
        if 'infostats_pop_emtr' in f.keys():
            self.infostats_pop_emtr=f['infostats_pop_emtr'][()]
            self.infostats_pop_tva=f['infostats_pop_tva'][()]
            
        if 'infostats_pop_potential_wage' in f.keys():
            self.infostats_pop_potential_wage=f['infostats_pop_potential_wage'][()]

        if 'pop_actions' in f.keys():
            self.pop_actions=f['pop_actions'][()]

        if 'infostats_wagetaxes_group' in f.keys():
            self.infostats_wagetaxes_group=f['infostats_wagetaxes_group'][()]
            
        if 'initial_reward' in f.keys():
            self.initial_reward=f['initial_reward'][()]
            self.average_discounted_reward=f['average_discounted_reward'][()]
            self.rewards_computed=False # vanhoissa tiedostoissa diskontattu palkkio on keskiarvo kaikkien ikien yli

        if 'average_undiscounted_reward' in f.keys():
            self.average_undiscounted_reward=f['average_undiscounted_reward'][()]
        else:
            self.average_undiscounted_reward=None

        if 'stat_pop_diswage5y' in f.keys():
            self.stat_pop_diswage5y=f['stat_pop_diswage5y'][()]

        if 'infostats_taxes_group' in f.keys():
            self.infostats_taxes_group=f['infostats_taxes_group'][()]
            self.infostats_etuustulo_group=f['infostats_etuustulo_group'][()]
            self.infostats_palkkatulo_group=f['infostats_palkkatulo_group'][()]
            self.infostats_ansiopvraha_group=f['infostats_ansiopvraha_group'][()]
            self.infostats_asumistuki_group=f['infostats_asumistuki_group'][()]
            self.infostats_valtionvero_group=f['infostats_valtionvero_group'][()]
            self.infostats_kunnallisvero_group=f['infostats_kunnallisvero_group'][()]
            self.infostats_ptel_group=f['infostats_ptel_group'][()]
            self.infostats_tyotvakmaksu_group=f['infostats_tyotvakmaksu_group'][()]
            self.infostats_tyoelake_group=f['infostats_tyoelake_group'][()]
            self.infostats_kokoelake_group=f['infostats_kokoelake_group'][()]
            self.infostats_opintotuki_group=f['infostats_opintotuki_group'][()]
            self.infostats_kotihoidontuki_group=f['infostats_kotihoidontuki_group'][()]
            self.infostats_sairauspaivaraha_group=f['infostats_sairauspaivaraha_group'][()]
            self.infostats_toimeentulotuki_group=f['infostats_toimeentulotuki_group'][()]
            self.infostats_tkelake_group=f['infostats_tkelake_group'][()]
            self.infostats_oveelake_group=f['infostats_oveelake_group'][()]
            self.infostats_veelake_group=f['infostats_veelake_group'][()]            
            self.infostats_sairausvakuutus_group=f['infostats_sairausvakuutus_group'][()]
            self.infostats_peruspvraha_group=f['infostats_peruspvraha_group'][()]
            self.infostats_kansanelake_group=f['infostats_kansanelake_group'][()]
            self.infostats_tyelpremium_group=f['infostats_tyelpremium_group'][()]
            self.infostats_tulot_netto_group=f['infostats_tulot_netto_group'][()]
        
        if 'infostats_ylevero_group' in f.keys():
            self.infostats_ylevero_group=f['infostats_ylevero_group'][()]
            self.infostats_alv_group=f['infostats_alv_group'][()]
            self.infostats_pvhoitomaksu_group=f['infostats_pvhoitomaksu_group'][()]
            self.infostats_tyotpvraha_group=f['infostats_tyotpvraha_group'][()]
        if 'infostats_lleft' in f.keys():
            self.infostats_lleft = f['infostats_lleft'][()]
        if 'infostats_pop_prefnoise' in f.keys():
            self.infostats_pop_prefnoise = f['infostats_pop_prefnoise'][()]
        else:
            self.infostats_pop_prefnoise = None # vanha tallennus, ei prefnoisea
        if 'infostats_pop_aitiyspaivaraha' in f.keys():
            self.infostats_pop_aitiyspaivaraha = f['infostats_pop_aitiyspaivaraha'][()]
        else:
            self.infostats_pop_aitiyspaivaraha = None # vanha tallennus
        if 'infostats_pop_sairauspaivaraha' in f.keys():
            self.infostats_pop_sairauspaivaraha = f['infostats_pop_sairauspaivaraha'][()]
        else:
            self.infostats_pop_sairauspaivaraha = None # vanha tallennus

        # tallennettu gini_coef voi olla laskettu vanhalla määritelmällä (henkilöiden neljännesvuositulot),
        # joten se lasketaan tarvittaessa uudelleen comp_gini():llä
        self.gini_coef=None

        if n_pop is not None:
            self.n_pop=n_pop

        if 'params' in f.keys():
            self.params=f['params'][()]
            try:
                self.params = json.loads(self.params)
            except:
                self.params = str(self.params)
        else:
            self.params=None

        if print_pop:
            print('n_pop {}'.format(self.n_pop))

        f.close()

        self.apply_group_weights()
        
    def scale_error(self,x,target=None,averaged=False):
        return (target-self.comp_scaled_consumption(x,averaged=averaged))

    def comp_total_reward(self,discounted=True,discountfactor=None):
        if not discounted:
            # simuloitu summa: mallin tavoitefunktiota ei painoteta väestön ryhmärakenteella
            rewstate = self.rewstate if self.group_rw is None else self._simuloidut.get('rewstate',self.rewstate)
            total_reward = np.sum(rewstate)
            rr=total_reward/self.n_pop
        else:
            rr=self.comp_realoptimrew(discountfactor) #total_reward/self.n_pop

        return rr
        
    def comp_total_netincome(self):
        '''
        Keskimääräiset vuotuiset nettotulot ja ekvivalenttitulot elossa olevaa henkilövuotta kohti.
        Rivi 0 (18,0 v) ei ole tallennettu, joten se jätetään pois.
        '''
        person_years = np.sum(self.alive[1:])*self.timestep
        rr = np.sum(self.infostats_tulot_netto[1:])/person_years
        eq = np.sum(self.infostats_equivalent_income[1:])/person_years
        return rr,eq


    def comp_budget(self,scale=True,debug=True,gender=False,g=0):
        '''
        Laskee menobudjetin
        - ei toimi sukupuolittain
        '''
        scalex = self.get_scalex(gender=gender,g=g)

        q={}
        if gender:
            if g == 0:
                gr = range(0,3)
            else:
                gr = range(3,6)
            q[self.labels['tyotulosumma']] = np.sum(np.sum(self.infostats_palkkatulo_group[:,gr],axis=1,keepdims=True)*scalex)
            q[self.labels['etuusmeno']] = np.sum(np.sum(self.infostats_etuustulo_group[:,gr],axis=1,keepdims=True)*scalex)
            q[self.labels['valtionvero']] = np.sum(np.sum(self.infostats_valtionvero_group[:,gr],axis=1,keepdims=True)*scalex)
            q[self.labels['kunnallisvero']] = np.sum(np.sum(self.infostats_kunnallisvero_group[:,gr],axis=1,keepdims=True)*scalex) 
            q[self.labels['ptel']] = np.sum(np.sum(self.infostats_ptel_group[:,gr],axis=1,keepdims=True)*scalex)
            q[self.labels['tyottomyysvakuutusmaksu']] = np.sum(np.sum(self.infostats_tyotvakmaksu_group[:,gr],axis=1,keepdims=True)*scalex)
            q[self.labels['tyottomyyspvraha']] = np.sum(np.sum(self.infostats_tyotpvraha_group[:,gr],axis=1,keepdims=True)*scalex)
            q[self.labels['ansiopvraha']] = np.sum(np.sum(self.infostats_ansiopvraha_group[:,gr],axis=1,keepdims=True)*scalex)
            q[self.labels['peruspvraha']] = np.sum(np.sum(self.infostats_peruspvraha_group[:,gr],axis=1,keepdims=True)*scalex)
            q[self.labels['asumistuki']] = np.sum(np.sum(self.infostats_asumistuki_group[:,gr],axis=1,keepdims=True)*scalex)
            q[self.labels['tyoelakemeno']] = np.sum(np.sum(self.infostats_tyoelake_group[:,gr],axis=1,keepdims=True)*scalex)
            q[self.labels['tyokyvyttomyyselakemeno']] = np.sum(np.sum(self.infostats_tkelake_group[:,gr],axis=1,keepdims=True)*scalex)
            q[self.labels['osittainenvanhuuselakemeno']] = np.sum(np.sum(self.infostats_oveelake_group[:,gr],axis=1,keepdims=True)*scalex)
            q[self.labels['vanhuuselakemeno']] = np.sum(np.sum(self.infostats_veelake_group[:,gr],axis=1,keepdims=True)*scalex)
            q[self.labels['kansanelakemeno']] = np.sum(np.sum(self.infostats_kansanelake_group[:,gr],axis=1,keepdims=True)*scalex)
            q[self.labels['kokoelakemeno']] = np.sum(np.sum(self.infostats_kokoelake_group[:,gr],axis=1,keepdims=True)*scalex)
            q[self.labels['tyoelakemaksu']] = np.sum(np.sum(self.infostats_tyelpremium_group[:,gr],axis=1,keepdims=True)*scalex)
            q[self.labels['opintotuki']] = np.sum(np.sum(self.infostats_opintotuki_group[:,gr],axis=1,keepdims=True)*scalex)
            q[self.labels['kotihoidontuki']] = np.sum(np.sum(self.infostats_kotihoidontuki_group[:,gr],axis=1,keepdims=True)*scalex)
            q[self.labels['sairauspaivaraha']] = np.sum(np.sum(self.infostats_sairauspaivaraha_group[:,gr],axis=1,keepdims=True)*scalex)
            q[self.labels['toimeentulotuki']] = np.sum(np.sum(self.infostats_toimeentulotuki_group[:,gr],axis=1,keepdims=True)*scalex)
            q[self.labels['sairausvakuutusmaksu']] = np.sum(np.sum(self.infostats_sairausvakuutus_group[:,gr],axis=1,keepdims=True)*scalex)
            q[self.labels['ylevero']] = np.sum(np.sum(self.infostats_ylevero_group[:,gr],axis=1,keepdims=True)*scalex)
        else:
            q[self.labels['tyotulosumma']] = np.sum(self.infostats_palkkatulo*scalex)
            q[self.labels['tyotulosumma eielakkeella']] = np.sum(self.infostats_palkkatulo_eielakkeella*scalex)
            q[self.labels['tyotulosumma, eläkkeellä']] = q[self.labels['tyotulosumma']] - q[self.labels['tyotulosumma eielakkeella']]
            q[self.labels['tyotulosumma opiskelijat']] = np.sum(self.infostats_palkkatulo_emp[:,12]*scalex[:,0]) # tila 16 (työssä oleva opiskelija) ei ole käytössä
            q[self.labels['tyotulosumma osa-aika']] = np.sum((self.infostats_palkkatulo_emp[:,10]+self.infostats_palkkatulo_emp[:,8])*scalex[:,0])
            q[self.labels['tyotulosumma kokoaika']] = np.sum((self.infostats_palkkatulo_emp[:,1]+self.infostats_palkkatulo_emp[:,9])*scalex[:,0])
            q[self.labels['etuusmeno']] = np.sum(self.infostats_etuustulo*scalex)
            q[self.labels['palkkaverot+maksut']] = np.sum(self.infostats_wagetaxes*scalex)
            q[self.labels['valtionvero']] = np.sum(self.infostats_valtionvero*scalex)
            q[self.labels['kunnallisvero']] = np.sum(self.infostats_kunnallisvero*scalex)
            q[self.labels['ptel']] = np.sum(self.infostats_ptel*scalex)
            q[self.labels['tyottomyysvakuutusmaksu']] = np.sum(self.infostats_tyotvakmaksu*scalex)
            q[self.labels['tyottomyyspvraha']] = np.sum(self.infostats_tyotpvraha*scalex)
            q[self.labels['ansiopvraha']] = np.sum(self.infostats_ansiopvraha*scalex)
            q[self.labels['peruspvraha']] = np.sum(self.infostats_peruspvraha*scalex)
            q[self.labels['asumistuki']] = np.sum(self.infostats_asumistuki*scalex)
            q[self.labels['tyoelakemeno']] = np.sum(self.infostats_tyoelake*scalex)
            q[self.labels['tyokyvyttomyyselakemeno']] = np.sum(self.infostats_tkelake*scalex)
            q[self.labels['osittainenvanhuuselakemeno']] = np.sum(self.infostats_oveelake*scalex)
            q[self.labels['vanhuuselakemeno']] = np.sum(self.infostats_veelake*scalex)
            q[self.labels['kansanelakemeno']] = np.sum(self.infostats_kansanelake*scalex)
            q[self.labels['kokoelakemeno']] = np.sum(self.infostats_kokoelake*scalex)
            q[self.labels['elatustuki']] = np.sum(self.infostats_elatustuki*scalex)
            q[self.labels['lapsilisa']] = np.sum(self.infostats_lapsilisa*scalex) #*17/18 skaalaus korjaisi sen, että lapsilisää maksetaan liian pitkään mallissa (FIXME)
            q[self.labels['tyoelakemaksu']] = np.sum(self.infostats_tyelpremium*scalex)
            q[self.labels['opintotuki']] = np.sum(self.infostats_opintotuki*scalex)
            q[self.labels['kotihoidontuki']] = np.sum(self.infostats_kotihoidontuki*scalex)
            q[self.labels['sairauspaivaraha']] = np.sum(self.infostats_sairauspaivaraha*scalex)
            q[self.labels['toimeentulotuki']] = np.sum(self.infostats_toimeentulotuki*scalex)
            q[self.labels['sairausvakuutusmaksu']] = np.sum(self.infostats_sairausvakuutus*scalex)
            q[self.labels['ylevero']] = np.sum(self.infostats_ylevero*scalex)

        if self.include_perustulo:
            q[self.labels['perustulo']] = np.sum(self.infostats_perustulo*scalex)

        q[self.labels['takuuelakemeno']] = q[self.labels['kokoelakemeno']]-q[self.labels['tyoelakemeno']]-q[self.labels['kansanelakemeno']]

        if gender:
            q[self.labels['isyyspaivaraha']] = self.sum_group_by_sex(self.infostats_isyyspaivaraha_group,self.infostats_isyyspaivaraha,gr,scalex,fallback=(g==0))
            q[self.labels['aitiyspaivaraha']] = self.sum_group_by_sex(self.infostats_aitiyspaivaraha_group,self.infostats_aitiyspaivaraha,gr,scalex,fallback=(g!=0))
            if self.infostats_lapsilisa_group is not None:
                q[self.labels['elatustuki']] = np.sum(np.sum(self.infostats_elatustuki_group[:,gr],axis=1,keepdims=True)*scalex)
                q[self.labels['lapsilisa']] = np.sum(np.sum(self.infostats_lapsilisa_group[:,gr],axis=1,keepdims=True)*scalex)
        else:
            q[self.labels['isyyspaivaraha']] = np.sum(self.infostats_isyyspaivaraha*scalex)
            q[self.labels['aitiyspaivaraha']] = np.sum(self.infostats_aitiyspaivaraha*scalex)
        pt = np.sum(self.infostats_perustulo*scalex)
        if pt>0.0:
            q[self.labels['perustulo']] = pt

        if gender:
            q[self.labels['pvhoitomaksu']] = np.sum(np.sum(self.infostats_pvhoitomaksu_group[:,gr],axis=1,keepdims=True)*scalex)
            q[self.labels['ta_maksut_elake']] = q[self.labels['tyoelakemaksu']]-q[self.labels['ptel']]
            q[self.labels['ta_maksut_muut']] = (0.2057-0.1695)*q[self.labels['tyotulosumma']] # karkea
            q[self.labels['ta_maksut']] = q[self.labels['ta_maksut_elake']]+q[self.labels['ta_maksut_muut']]
            if self.include_perustulo:
                q[self.labels['verotettava etuusmeno']] = q[self.labels['kokoelakemeno']]+q[self.labels['tyottomyyspvraha']]+q[self.labels['aitiyspaivaraha']]+q[self.labels['isyyspaivaraha']]+q[self.labels['perustulo']]+q[self.labels['sairauspaivaraha']]+q[self.labels['kotihoidontuki']]+q[self.labels['opintotuki']]
            else:
                q[self.labels['verotettava etuusmeno']] = q[self.labels['kokoelakemeno']]+q[self.labels['tyottomyyspvraha']]+q[self.labels['aitiyspaivaraha']]+q[self.labels['isyyspaivaraha']]+q[self.labels['sairauspaivaraha']]+q[self.labels['kotihoidontuki']]+q[self.labels['opintotuki']]

            q[self.labels['nettotulot']] = np.sum(np.sum(self.infostats_tulot_netto_group[:,gr],axis=1,keepdims=True)*scalex)
            q[self.labels['alv']] = np.sum(np.sum(self.infostats_alv_group[:,gr],axis=1,keepdims=True)*scalex)
            q[self.labels['verot+maksut']] = q[self.labels['sairausvakuutusmaksu']] + q[self.labels['pvhoitomaksu']] + q[self.labels['ylevero']] + q[self.labels['tyottomyysvakuutusmaksu']] + \
                q[self.labels['valtionvero']] + q[self.labels['kunnallisvero']] + q[self.labels['ptel']]
            q[self.labels['verot+maksut+alv']] = q[self.labels['verot+maksut']]+q[self.labels['alv']]
            q[self.labels['muut tulot']] = q[self.labels['etuusmeno']]-q[self.labels['verot+maksut+alv']]
            q[self.labels['verot+maksut+alv+ta']] = q[self.labels['verot+maksut+alv']]+q[self.labels['ta_maksut_elake']] + q[self.labels['ta_maksut_muut']]
            q[self.labels['julkinen talous, netto']] = q[self.labels['verot+maksut+alv+ta']] - q[self.labels['etuusmeno']]
        else:
            q[self.labels['pvhoitomaksu']] = np.sum(self.infostats_pvhoitomaksu*scalex)

            q[self.labels['ta_maksut_elake']] = q[self.labels['tyoelakemaksu']]-q[self.labels['ptel']]
            q[self.labels['ta_maksut_muut']] = (0.2057-0.1695)*q[self.labels['tyotulosumma']] # karkea
            q[self.labels['ta_maksut']] = q[self.labels['ta_maksut_elake']]+q[self.labels['ta_maksut_muut']]
            if self.include_perustulo:
                q[self.labels['verotettava etuusmeno']] = q[self.labels['kokoelakemeno']]+q[self.labels['tyottomyyspvraha']]+q[self.labels['aitiyspaivaraha']]+q[self.labels['isyyspaivaraha']]+q[self.labels['perustulo']]+q[self.labels['sairauspaivaraha']]+q[self.labels['kotihoidontuki']]+q[self.labels['opintotuki']]
            else:
                q[self.labels['verotettava etuusmeno']] = q[self.labels['kokoelakemeno']]+q[self.labels['tyottomyyspvraha']]+q[self.labels['aitiyspaivaraha']]+q[self.labels['isyyspaivaraha']]+q[self.labels['sairauspaivaraha']]+q[self.labels['kotihoidontuki']]+q[self.labels['opintotuki']]
            q[self.labels['alv']] = np.sum(self.infostats_alv*scalex)
            q[self.labels['verot+maksut']] = q[self.labels['sairausvakuutusmaksu']] + q[self.labels['pvhoitomaksu']] + q[self.labels['ylevero']] + q[self.labels['tyottomyysvakuutusmaksu']] + \
                q[self.labels['valtionvero']] + q[self.labels['kunnallisvero']] + q[self.labels['ptel']]
            q[self.labels['verot+maksut+alv']] = q[self.labels['verot+maksut']]+q[self.labels['alv']]
            q[self.labels['muut tulot']] = q[self.labels['etuusmeno']]-q[self.labels['verot+maksut+alv']]
            q[self.labels['verot+maksut+alv+ta']] = q[self.labels['verot+maksut+alv']]+q[self.labels['ta_maksut_elake']] + q[self.labels['ta_maksut_muut']]
            q[self.labels['julkinen talous, netto']] = q[self.labels['verot+maksut+alv+ta']] - q[self.labels['etuusmeno']]

            q[self.labels['nettotulot']] = np.sum(self.infostats_tulot_netto*scalex)

        if False:
            q[self.labels['tulot_netto_v2']] = q[self.labels['tyotulosumma']]+q[self.labels['etuusmeno']]-q[self.labels['verot+maksut+alv']] # pvhoitomaksu sisältyy jo verot+maksut-erään
            q[self.labels['etuusmeno_v2']] = q[self.labels['tyottomyyspvraha']]+q[self.labels['kansanelakemeno']]+q[self.labels['takuuelakemeno']]+q[self.labels['opintotuki']]+q[self.labels['isyyspaivaraha']]+\
                q[self.labels['aitiyspaivaraha']]+q[self.labels['sairauspaivaraha']]+q[self.labels['toimeentulotuki']]+\
                q[self.labels['asumistuki']]+q[self.labels['kotihoidontuki']]+q[self.labels['elatustuki']]+q[self.labels['lapsilisa']] + q[self.labels['kokoelakemeno']]
            q[self.labels['verot+maksut_v2']] = q[self.labels['valtionvero']]+q[self.labels['kunnallisvero']]+q[self.labels['tyottomyysvakuutusmaksu']]+\
                q[self.labels['ylevero']]+q[self.labels['sairausvakuutusmaksu']]+q[self.labels['ptel']]
        
        return q

    def sum_group_by_sex(self,var_group,var_total,gr,scalex,fallback):
        '''
        Sukupuolen menot ryhmittäisestä taulukosta. Vanhoissa tuloksissa ryhmäjakoa ei ole:
        silloin koko meno kohdistetaan sukupuoleen, jolle fallback on tosi (äitiyspäiväraha naisille,
        isyyspäiväraha miehille), muuten nolla.
        '''
        if var_group is not None:
            return np.sum(np.sum(var_group[:,gr],axis=1,keepdims=True)*scalex)
        elif fallback:
            return np.sum(var_total*self.get_scalex())
        else:
            return 0.0

    def comp_ps_norw(self):
        return self.salaries_emp[:,1]+self.salaries_emp[:,10]
        
    def comp_family_matrix(self):
        spouse_g = np.zeros((3,3))
        if self.infostats_pop_puoliso.shape[1]<10:
            print('infostats_pop_puoliso.shape',self.infostats_pop_puoliso.shape,'incorrect')
            return
        rw = self.get_group_rw()
        for t in range(self.n_time):
            for k in range(0,self.n_pop,2):
                if self.infostats_pop_puoliso[t,k]>0 and self.popempstate[t,k] not in (15,self.ABROAD):
                    m_g=int(self.infostats_group[k,0])
                    p_g=int(self.infostats_group[k+1,0])-3
                    spouse_g[m_g,p_g] += 0.5*(rw[t,m_g]+rw[t,p_g+3]) # pariskunnalla puolisoiden painojen keskiarvo

        spouse_g /= np.sum(spouse_g)

        q = {}
        q['male basic'] = spouse_g[0,:]
        q['male secondary'] = spouse_g[1,:]
        q['male higher'] = spouse_g[2,:]

        df = pd.DataFrame.from_dict(q,orient='index',columns=['female basic','female secondary','female higher'])
        #df.['basic']=spouse_g[:,0]
        #df['secondary']=spouse_g[:,1]
        #df['higher']=spouse_g[:,2]

        print('cross-sections',df)

    def comp_household_incomes(self):
        '''
        Vuotuiset ekvivalentit käytettävissä olevat tulot ja henkilöpainot tulonjakotilastojen tapaan.

        - vuositulo = neljän neljänneksen nettotulojen summa (rivit 1-4 = ikä 18,25-19,0 jne.);
          rivi 0 (18,0 v) ei ole tallennettu, joten se jää pois
        - kotitalous ja lapset vuoden viimeisen neljänneksen tilanteen mukaan; vuoden lopussa kuolleet jäävät pois
        - pariskunnan tulot yhteen, OECD:n muunnettu asteikko 1 + 0,5 (puoliso) + 0,3 lasta kohti
          (mallissa vain alle 18-vuotiaiden määrä, joten 14-17-vuotiaat saavat painon 0,3 eikä 0,5)
        - yksinasuvien lapset ovat naisen kotitaloudessa, ellei nainen ole kuollut (kuten add_v12:ssa)
        - jokainen kotitalous painotetaan henkilömäärällään (aikuiset+lapset) ja ikärakenteella get_scalex()

        Ilman save_pop-tietoja (puoliso, lapset) jokainen henkilö on oma kotitaloutensa.

        Palauttaa (tulot, painot) vuositasolla
        '''
        n_years = (self.n_time-1)//4
        rows = 1+4*np.arange(n_years)[:,None]+np.arange(4)[None,:] # (vuosi, neljännes)
        te = rows[:,-1] # vuoden viimeinen neljännes
        annual = self.infostats_poptulot_netto[rows,:].sum(axis=1) # (vuosi, henkilö)
        alive = ~(self.get_alivemask()[te,:])
        pw = np.asarray(self.get_scalex())[te,:1]*self.get_pop_weights(te) # henkilöiden painot iän ja ryhmän mukaan
        agew_m,agew_s = pw[:,0::2],pw[:,1::2]

        puoliso = getattr(self,'infostats_pop_puoliso',None)
        lapset = getattr(self,'infostats_pop_children_under18',None)
        if not self.save_pop or puoliso is None or lapset is None:
            w = np.asarray(self.get_scalex())[te,:1]*self.get_pop_weights(te)
            return annual[alive],w[alive]

        m_inc,s_inc = annual[:,0::2],annual[:,1::2]
        m_alive,s_alive = alive[:,0::2],alive[:,1::2]
        c = lapset[te,0::2].astype(float)
        married = (puoliso[te,0::2]>0) & m_alive & s_alive

        # pariskunnat
        inc_c = (m_inc+s_inc)[married]/(1.5+0.3*c[married])
        w_c = ((2.0+c)*0.5*(agew_m+agew_s))[married] # pariskunnalla puolisoiden keskiarvo
        # yksin asuvat
        single_m = m_alive & ~married
        single_s = s_alive & ~married
        c_m = np.where(s_alive,0.0,c) # miehellä lapset vain, jos nainen on kuollut
        c_s = c
        inc_m = m_inc[single_m]/(1.0+0.3*c_m[single_m])
        w_m = ((1.0+c_m)*agew_m)[single_m]
        inc_s = s_inc[single_s]/(1.0+0.3*c_s[single_s])
        w_s = ((1.0+c_s)*agew_s)[single_s]

        return np.concatenate([inc_c,inc_m,inc_s]),np.concatenate([w_c,w_m,w_s])

    @staticmethod
    def weighted_gini(x,w):
        '''
        Painotettu Gini-kerroin (%)
        '''
        order = np.argsort(x)
        x,w = np.asarray(x,dtype=float)[order],np.asarray(w,dtype=float)[order]
        cw = np.cumsum(w)
        W = cw[-1]
        G = np.sum(w*(2*cw-w)*x)/(W*np.sum(w*x))-1.0
        return 100*G

    @staticmethod
    def weighted_median(x,w):
        order = np.argsort(x)
        x,w = np.asarray(x,dtype=float)[order],np.asarray(w,dtype=float)[order]
        cw = np.cumsum(w)
        return x[np.searchsorted(cw,0.5*cw[-1])]

    def comp_uncertainty(self,emp,emp_htv=None,start=19,end=68):
        min_cage=max(0,self.map_age(start))
        max_cage=self.map_age_end(end)

        tyollosuus,htvosuus,tyot_osuus,kokotyo_osuus,osatyo_osuus=self.comp_employed_ratio(emp,emp_htv=emp_htv)
        haj = np.mean(np.std(tyollosuus[min_cage:max_cage]))
        return haj

    def comp_gini(self,household=True):
        '''
        Laske Gini-kerroin (%) vuotuisista ekvivalenteista kotitaloustuloista (comp_household_incomes).
        household=False: henkilöiden omat vuositulot, painotettuna ikärakenteella
        '''
        if household:
            income,w = self.comp_household_incomes()
        else:
            n_years = (self.n_time-1)//4
            rows = 1+4*np.arange(n_years)[:,None]+np.arange(4)[None,:]
            te = rows[:,-1]
            annual = self.infostats_poptulot_netto[rows,:].sum(axis=1)
            alive = ~(self.get_alivemask()[te,:])
            wall = np.asarray(self.get_scalex())[te,:1]*self.get_pop_weights(te)
            income,w = annual[alive],wall[alive]

        return self.weighted_gini(income,w)

    def comp_gini_v3(self):
        '''
        Vanha nimi kotitalouksien Gini-kertoimelle
        '''
        return self.comp_gini(household=True)

    def comp_pienituloisuus(self,level=12_000):
        '''
        Pienituloisuus vuotuisista ekvivalenteista kotitaloustuloista, henkilöpainoin:
        osuudet alle 50 % ja 60 % mediaanista sekä alle level euroa vuodessa
        '''
        income,w = self.comp_household_incomes()
        W = np.sum(w)
        median = self.weighted_median(income,w)
        ratio_med50 = np.sum(w[income<0.50*median])/W
        ratio_med60 = np.sum(w[income<0.60*median])/W
        pt_levl = np.sum(w[income<level])/W
        
        return ratio_med50,ratio_med60,pt_levl
                

    def comp_group_ps(self):
        return self.comp_palkkasumma(grouped=True)

    def comp_palkkasumma(self,start=18,end=68,grouped=False,scale_time=True):
        '''
        Computes the sum of actually paid wages either by groups or as an aggregate
        '''
        demog2=self.empstats.get_demog()

        if not self.save_pop:
            if grouped:
                print('comp_palkkasumma: not enough data for exact grouping (save_pop=False)')
                return
            else:
                scalex=demog2/self.alive
                return np.sum(self.infostats_palkkatulo*scalex),0

        if scale_time:
            scale=self.timestep
        else:
            scale=1.0

        min_cage=self.map_age(start)
        max_cage=self.map_age_end(end)

        if grouped:
            scalex=demog2/self.alive
            rw = self.get_group_rw()
            ps = np.zeros((self.n_time,6))
            ps_norw = np.zeros((self.n_time,6))
            a_ps = np.zeros(6)
            a_ps_norw = np.zeros(6)
            for k in range(self.n_pop):
                g=int(self.infostats_group[k,0])
                for t in range(min_cage,max_cage):
                    e=int(self.popempstate[t,k])
                    if e in self.palkka_states:
                        ps[t,g] += self.infostats_pop_wage[t,k]
                        ps_norw[t,g] += self.infostats_pop_wage[t,k]
                    elif e in set([8,9]):
                        ps[t,g] += self.infostats_pop_wage[t,k]
            for g in range(6):
                a_ps[g] = np.sum(scalex[min_cage:max_cage,0]*rw[min_cage:max_cage,g]*ps[min_cage:max_cage,g])
                a_ps_norw[g] = np.sum(scalex[min_cage:max_cage,0]*rw[min_cage:max_cage,g]*ps_norw[min_cage:max_cage,g])
        else:
            scalex=demog2/self.alive
            rw = self.get_group_rw()
            ps = np.zeros((self.n_time,1))
            ps_norw = np.zeros((self.n_time,1))

            for k in range(self.n_pop):
                w = rw[:,int(self.infostats_group[k,0])]
                for t in range(min_cage,max_cage):
                    e=int(self.popempstate[t,k])
                    if e in self.palkka_states:
                        ps[t,0] += self.infostats_pop_wage[t,k]*w[t]
                        ps_norw[t,0] += self.infostats_pop_wage[t,k]*w[t]
                    elif e in set([8,9]):
                        ps[t,0] += self.infostats_pop_wage[t,k]*w[t]

            a_ps = np.sum(scalex[min_cage:max_cage,0]*ps[min_cage:max_cage,0])
            a_ps_norw = np.sum(scalex[min_cage:max_cage,0]*ps_norw[min_cage:max_cage,0])

        return a_ps,a_ps_norw
    
    def comp_potential_palkkasumma(self,start=18,end=70,grouped=False,scale_time=True,full=False,include_kela=False):
        '''
        Laskee menetetyn palkkasumman joko tiloittain tai aggregaattina
        '''
        demog2=self.empstats.get_demog()

        if scale_time:
            scale=self.timestep
        else:
            scale=1.0

        min_cage=self.map_age(start)
        max_cage=self.map_age_end(end)

        if grouped:
            scalex=demog2/self.alive
            rw = self.get_group_rw()
            ps = np.zeros((self.n_time,self.n_states))
            a_ps = np.zeros(self.n_states)
            for k in range(self.n_pop):
                w = rw[:,int(self.infostats_group[k,0])]
                for t in range(min_cage,max_cage):
                    e=int(self.popempstate[t,k])
                    if e in self.palkka_states or e in {8,9}:
                        ps[t,e] += self.infostats_pop_wage[t,k]*w[t]
                    elif e in set([0,2,3,4,5,6,7,10,11,12,13,14,16,17,19]):
                        if include_kela:
                            ps[t,e] += self.infostats_pop_potential_wage[t,k]*(1-self.infostats_pop_wage_reduction[t,k])*w[t]
                        else:
                            if self.infostats_paid_tyel_pension[t,k]>0:
                                ps[t,e] += self.infostats_pop_potential_wage[t,k]*(1-self.infostats_pop_wage_reduction[t,k])*w[t]
            for g in range(self.n_states):
                a_ps[g] = np.sum(scalex[min_cage:max_cage,0]*ps[min_cage:max_cage,g])
        else:
            scalex=demog2/self.alive
            rw = self.get_group_rw()
            ps = np.zeros((self.n_time,1))
            ps_norw = np.zeros((self.n_time,1))

            for k in range(self.n_pop):
                w = rw[:,int(self.infostats_group[k,0])]
                for t in range(min_cage,max_cage):
                    e=int(self.popempstate[t,k])
                    if e in set([3,14,17]):
                        ps[t,0] += self.infostats_pop_potential_wage[t,k]*(1-self.infostats_pop_wage_reduction[t,k])*w[t]

            a_ps = np.sum(scalex[min_cage:max_cage,0]*ps[min_cage:max_cage,0])

        if full:
            return a_ps,ps
        else:
            return a_ps

    def comp_potential_disab(self,start=18,end=70,scale_time=True,include_kela=False):
        '''
        Laskee menetetyn palkkasumman joko tiloittain tai aggregaattina
        '''
        demog2=self.empstats.get_demog()

        if scale_time:
            scale=self.timestep
        else:
            scale=1.0

        min_cage=self.map_age(start)
        max_cage=self.map_age_end(end)

        scalex=demog2/self.alive 
        ps = np.zeros((self.n_time,1))
        rw = self.get_group_rw()
        for k in range(self.n_pop):
            w = rw[:,int(self.infostats_group[k,0])]
            for t in range(min_cage,max_cage):
                if int(self.popempstate[t,k])==3:
                    if include_kela:
                        ps[t,0] += self.stat_pop_diswage5y[k,0]*w[t]
                    else:
                        if self.infostats_paid_tyel_pension[t,k]>0:
                            ps[t,0] += self.stat_pop_diswage5y[k,0]*w[t]

        ps *= scale
        a_ps = np.sum(scalex[min_cage:max_cage,0]*ps[min_cage:max_cage,0])

        return a_ps,ps

    def comp_tkstats(self):
        '''
        Laskee työkyvyttömyyseläkkeisiin menetetty työpanos
        '''
        return self.comp_potempstats(3)

    def comp_potempstats(self,e):
        '''
        Laskee tilassa e menetetyn työpanoksen
        '''
        menetetty_palkka_reduced = np.zeros((self.n_time,1))
        tk = np.zeros((self.n_time,1))
        
        retage=self.map_age(self.min_retirementage)
        #pot=self.comp_potential_palkkasumma()
        allowed = set([e])

        rw = self.get_group_rw()
        for k in range(self.n_pop):
            w = rw[:,int(self.infostats_group[k,0])]
            for t in range(retage):
                if self.popempstate[t,k] in allowed:
                    menetetty_palkka_reduced[t] += self.infostats_pop_potential_wage[t,k]*(1-self.infostats_pop_wage_reduction[t,k])*w[t]
                    tk[t] += w[t]

        demog2=self.empstats.get_demog()
        scalex=demog2/self.alive

        sum1 = np.sum(menetetty_palkka_reduced*scalex)
        sum2 = sum1*2.13 # työpanos
        n_tk = np.sum(tk*scalex)

        return sum1,sum2,n_tk
        
    def comp_stats_agegroup(self,border=[19,35,50],doprint=True):
        n_groups=len(border)
        low=border.copy()
        high=border.copy()
        high[0:n_groups-1] = border[1:n_groups]
        high[-1] = 65
        employed = np.zeros(n_groups)
        unemployed = np.zeros(n_groups)
        ahtv = np.zeros(n_groups)
        parttimeratio = np.zeros(n_groups)
        unempratio = np.zeros(n_groups)
        empratio = np.zeros(n_groups)
        i_ps = np.zeros(n_groups)
        i_ps_norw = np.zeros(n_groups)
        for n in range(n_groups):
            l=low[n]
            h=high[n]
            emp_htv2 = np.sum(self.episodestats.emp_htv,axis=1)
            # FIXME
            htv,tyollvaikutus,tyollaste,tyotosuus,tyottomat,osatyollaste=\
                self.comp_unemp_simstats_agegroups(self.empstate,scale_time=True,start=l,end=h,emp_htv=emp_htv2)
            ps,ps_norw=self.comp_palkkasumma(start=l,end=h)

            if doprint:
                print(f'l {l} h {h}\nhtv {htv}\ntyollaste {tyollaste}\ntyotosuus {tyotosuus}\ntyottomat {tyottomat}\nosatyollaste {osatyollaste}\nps {ps}')

            employed[n] = tyollvaikutus
            ahtv[n] = htv
            unemployed[n] = tyottomat
            unempratio[n] = tyotosuus
            empratio[n] = tyollaste
            parttimeratio[n] = osatyollaste
            i_ps[n] = ps
            i_ps_norw[n] = ps_norw

        return employed,ahtv,unemployed,parttimeratio,i_ps,i_ps_norw,unempratio,empratio

    def comp_employed_ratio(self,emp,emp_htv=None):
        tyoll_osuus,htv_osuus = self.comp_employed_ratio_by_age(emp,emp_htv=emp_htv)
        tyot_osuus = self.comp_unemployed_ratio_by_age(emp)
        kokotyo_osuus,osatyo_osuus = self.comp_parttime_ratio_by_age(emp)

        return tyoll_osuus,htv_osuus,tyot_osuus,kokotyo_osuus,osatyo_osuus

    def comp_parttime_aggregate(self,emp=None,start=20,end=63.5,scale_time=True,grouped=False,g=0):
        '''
        Lukumäärätiedot (EI HTV!)
        '''

        if emp is None:
            if grouped:
                emp=self.gempstate[:,:,g]
            else:
                emp=self.empstate

        if not self.minimal:
            nn = self.alive[:,0][:,None]
            tyossa=(emp[:,1]+emp[:,10]+emp[:,8]+emp[:,9])/nn
            osatyossa=(emp[:,10]+emp[:,8])/nn
        else:
            nn = np.sum(emp,1)
            tyossa=emp[:,1]/nn
            osatyossa=0*tyossa

        osatyo_osuus=self.comp_state_stats(osatyossa,start=start,end=end)
        kokotyo_osuus=1-osatyo_osuus

        return kokotyo_osuus,osatyo_osuus

    def comp_parttime_ratio_by_age(self,emp=None,grouped=False,g=0):
        if emp is None:
            if grouped:
                emp=self.gempstate[:,:,g]
            else:
                emp=self.empstate

        osatyo_osuus=0
        kokotyo_osuus=0
        if self.minimal:
            nn = np.sum(emp,1)
            kokotyo_osuus=(emp[:,1])/nn
            osatyo_osuus=(emp[:,3])/nn
        else:
            nn = self.galive[:,g] if grouped else self.alive[:,0] # ryhmälle g ryhmän elossa olevat, emp on ryhmän (n_time,n_states)
            kokotyo_osuus=(emp[:,1]+emp[:,9])/nn
            osatyo_osuus=(emp[:,8]+emp[:,10])/nn

        osatyo_osuus = np.reshape(osatyo_osuus,(osatyo_osuus.shape[0],1))
        kokotyo_osuus = np.reshape(kokotyo_osuus,(osatyo_osuus.shape[0],1))

        return kokotyo_osuus,osatyo_osuus

    def comp_children_ages(self,scale_time=True):
        '''
        Palauta lasten määrä ikäryhmittäin
        '''
        min_cage = self.min_age
        max_cage = min(75,self.max_age)+self.timestep
        x = np.arange(self.min_age,max_cage,1.0)
        c3,c7,c18,c_vrt = self.comp_children()
        c3 = self.sum_q_to_a(c3) # annualize
        c7 = self.sum_q_to_a(c7) # annualize
        c18 = self.sum_q_to_a(c18) # annualize
        
        return x,c3,c7,c18,c_vrt

    def comp_household_children(self,rows):
        '''
        Kotitalouksien määrä alle 18-vuotiaiden lasten lukumäärän mukaan (0...10, viimeinen luokka 11+),
        riveiltä rows väestötasolle ja vuositasolle skaalattuna.
        Pariskunta on yksi kotitalous; yksin asuvien lapset ovat naisen kotitaloudessa, ellei nainen ole kuollut
        (kuten add_v12:ssa ja comp_household_incomes:ssa). Kuolleet jäävät pois.
        '''
        dead = self.get_alivemask()
        sx = np.asarray(self.get_scalex(),dtype=float)[:,0]
        counts = np.zeros(12)
        for t in rows:
            c = self.infostats_pop_children_under18[t,0::2].astype(int)
            m_alive,s_alive = ~dead[t,0::2],~dead[t,1::2]
            married = (self.infostats_pop_puoliso[t,0::2]>0) & m_alive & s_alive
            w = sx[t]*self.timestep*self.get_pop_weights([t])[0] # rivit ovat neljänneksiä, demografia vuosikohorttia
            w_m,w_s = w[0::2],w[1::2]
            single_w = s_alive & ~married
            single_m = m_alive & ~married
            c_m = np.where(s_alive,0,c)
            np.add.at(counts,np.minimum(c[married],11),0.5*(w_m+w_s)[married]) # pariskunnalla puolisoiden keskiarvo
            np.add.at(counts,np.minimum(c[single_w],11),w_s[single_w])
            np.add.at(counts,np.minimum(c_m[single_m],11),w_m[single_m])
        return counts

    def comp_children_hist(self,max_age=75):
        '''
        Lapsiperheet (vähintään yksi alle 18v lapsi) lasten lukumäärän mukaan, vanhemmat 18-max_age-vuotiaita.
        Palauttaa määrät luokille 1,...,10,11+ ja luokkarajat
        '''
        rows = range(1,self.map_age(min(max_age,self.max_age))+1) # rivi 0 (18,0 v) ei ole tallennettu
        counts = self.comp_household_children(rows)
        return counts[1:], np.arange(0.5,12.5,1.0)

    def comp_children_age_hist(self,age=40):
        '''
        Kotitaloudet lasten lukumäärän mukaan, kun vanhemmat ovat age-vuotiaita (neljä neljännestä).
        Palauttaa määrät luokille 0,...,10,11+ ja luokkarajat
        '''
        t0 = max(1,self.map_age(age))
        counts = self.comp_household_children(range(t0,t0+self.inv_timestep))
        return counts, np.arange(-0.5,12.5,1.0)

    def comp_births_by_age(self,max_age=75):
        '''
        Mallin syntyneet vuodessa äidin iän mukaan, väestötasolle skaalattuna.
        Syntymät päätellään lasten lukumäärien kasvusta neljänneksessä: max(0, Δalle3v, Δalle7v, Δalle18v),
        jolloin lapsen vanheneminen ryhmästä toiseen ei peitä samalla neljänneksellä syntynyttä.
        Palauttaa iät (18,...,max_age) ja syntyneet
        '''
        dead = self.get_alivemask()
        c3,c7,c18 = (getattr(self,f'infostats_pop_children_under{k}')[:,1::2].astype(int) for k in (3,7,18))
        births = np.maximum.reduce([np.zeros_like(c3[1:]),np.diff(c3,axis=0),np.diff(c7,axis=0),np.diff(c18,axis=0)])
        demog_women = self.empstats.get_demog_bysex()[:,1]
        ages = np.arange(self.min_age,max_age+1)
        out = np.zeros(len(ages))
        for k,a in enumerate(ages):
            rates = []
            for t in range(self.map_age(a),self.map_age(a)+self.inv_timestep):
                if t<2 or t>=self.n_time: # rivit 0 ja 1: ei edellistä tallennettua neljännestä
                    continue
                alive_w = ~dead[t,1::2]
                if alive_w.sum()>0:
                    w = self.get_pop_weights([t])[0,1::2][alive_w] # naisten painot ryhmän mukaan
                    rates.append(np.sum(births[t-1][alive_w]*w)/np.sum(w))
            if rates: # syntyneitä naista kohti vuodessa (puuttuvat neljännekset keskiarvolla) kertaa naisten määrä
                out[k] = np.mean(rates)*self.inv_timestep*demog_women[self.map_age(a)]
        return ages,out

    # työttömyys

    def comp_unemployed_ratio_by_age(self,emp=None,grouped=False,g=0,per_pop=True):
        if emp is None:
            if grouped:
                emp=self.gempstate[:,:,g]
            else:
                emp=self.empstate

        if self.minimal:
            tyot_osuus = emp[:,0]/np.sum(emp,1)
            tyot_osuus = np.reshape(tyot_osuus,(tyot_osuus.shape[0],1))
        else:
            # työllisiksi lasketaan kokoaikatyössä olevat, osa-aikaiset, ve+työ, ve+osatyö
            # suhteessa väestöön
            if per_pop:
                nn = (self.galive[:,g] if grouped else self.alive[:,0])[:,None] # ryhmälle ryhmän elossa olevat
            else:
                nn = self.comp_workforce(emp)

            tyot_osuus=(emp[:,0]+emp[:,4]+emp[:,13])[:,None]/np.maximum(1,nn)

        return tyot_osuus

    def comp_unemployed_aggregate(self,emp=None,start=20,end=63.5,scale_time=True,grouped=False,g=0,per_pop=True):
        if emp is None:
            if grouped:
                emp=self.gempstate[:,:,g]
            else:
                emp=self.empstate

        if self.minimal:
            tyot_osuus=emp[:,0]/np.sum(emp,1)
        else:
            if per_pop:
                nn = self.galive[:,g] if grouped else self.alive[:,0]
            else:
                nn = self.comp_workforce(emp)

            if len(nn.shape)>1:
                tyot_osuus=(emp[:,0]+emp[:,4]+emp[:,13])/nn[:,0]
            else:
                tyot_osuus=(emp[:,0]+emp[:,4]+emp[:,13])/nn

        unemp=self.comp_state_stats(tyot_osuus,start=start,end=end)

        return unemp

    def comp_unemployed_detailed(self,emp,per_pop=False):
        if self.minimal:
            ansiosid_osuus=emp[:,0]/np.sum(emp,1)
            tm_osuus=ansiosid_osuus*0
        else:
            # työllisiksi lasketaan kokoaikatyössä olevat, osa-aikaiset, ve+työ, ve+osatyö
            # isyysvapaalla olevat jötetty pois, vaikka vapaa kestöö alle 3kk
            if per_pop:
                nn = self.alive[:,0][:,None]
            else:
                nn = self.comp_workforce(emp)

            ansiosid_osuus=(emp[:,0]+emp[:,4])[:,None]/nn
            tm_osuus=(emp[:,13])[:,None]/nn

        return ansiosid_osuus,tm_osuus    

    def comp_unemp_stats_by_group(self,emp=None,scale_time=True,start=19,end=68,per_pop=True):
        '''
        Laskee työttömien osuuden ryhmittäin ja ikäluokittain
        '''
        if emp is None:
            emp=self.gempstate

        if self.minimal:
            tyot_osuus = emp[:,0]/np.sum(emp,1)
            tyot_osuus = np.reshape(tyot_osuus,(tyot_osuus.shape[0],1))
        else:
            # työllisiksi lasketaan kokoaikatyössä olevat, osa-aikaiset, ve+työ, ve+osatyö
            # suhteessa väestöön
            if per_pop: # self.galive = np.zeros((self.n_time,self.n_groups),dtype = np.int64)
                nn = np.maximum(1,self.galive[:,:])
            else:
                nn = np.maximum(1,self.comp_workforce_group(emp))

            tyot_osuus=(emp[:,0,:]+emp[:,4,:]+emp[:,13,:])/nn

        return tyot_osuus

    def comp_unemp_stats_agg(self,emp=None,scale_time=True,start=19,end=68,per_pop=True):
        '''
        Laskee työttömien osuuden yhteensä
        '''
        return self.comp_unemployed_aggregate(emp=emp,start=start,end=end,scale_time=scale_time,grouped=False,g=0,per_pop=per_pop)

    def comp_tyollisyys_stats(self,emp,scale_time=True,start=19,end=68,only_groups=False,agegroups=False,emp_htv=None):
        if agegroups:
            return self.comp_unemp_simstats_agegroups(emp,scale_time=scale_time,start=start,end=end,only_groups=only_groups,emp_htv=emp_htv)
        else:
            return self.comp_unemp_simstats_aggregate(emp,scale_time=scale_time,start=start,end=end,only_groups=only_groups,emp_htv=emp_htv)

    def comp_unemp_simstats_agegroups(self,emp,scale_time=True,start=19,end=68,only_groups=False,emp_htv=None):
        demog2 = self.empstats.get_demog()

        if scale_time:
            scale = self.timestep
        else:
            scale = 1.0

        min_cage = max(0,self.map_age(start))
        max_cage = self.map_age_end(end)

        scalex = demog2[min_cage:max_cage]*scale
        tyollosuus,htvosuus,tyott_osuus,kokotyo_osuus,osatyo_osuus = self.comp_employed_ratio(emp,emp_htv=emp_htv)

        htv_ika = scalex*htvosuus[min_cage:max_cage]
        tyolliset_ika = scalex*tyollosuus[min_cage:max_cage]
        tyottomat_ika = scalex*tyott_osuus[min_cage:max_cage]
        tyot_osuus = self.comp_unemployed_aggregate(emp,start=start,end=end,per_pop=True)
        tyot_aste = self.comp_unemployed_aggregate(emp,start=start,end=end,per_pop=False)
        osatyolliset_ika = scalex*osatyo_osuus[min_cage:max_cage]
        kokotyollvaikutus_ika = scalex*kokotyo_osuus[min_cage:max_cage]
        haj = np.mean(np.std(tyollosuus[min_cage:max_cage]))
        tyoll_osuus = tyollosuus[min_cage:max_cage]
        osatyoll_osuus = osatyo_osuus[min_cage:max_cage]
        kokotyoll_osuus = kokotyo_osuus[min_cage:max_cage]
        tyottomien_osuus = tyott_osuus[min_cage:max_cage]
        tyot_aste_age = self.comp_unemployed_ratio_by_age(emp,per_pop=False)
        tyottomyys_aste = tyot_aste_age[min_cage:max_cage]

        return htv_ika,tyolliset_ika,tyottomat_ika,osatyolliset_ika,kokotyollvaikutus_ika,tyoll_osuus,osatyoll_osuus,kokotyoll_osuus,tyottomien_osuus,tyottomyys_aste

    def comp_unemp_simstats_aggregate(self,emp,scale_time=True,start=19,end=68,only_groups=False,emp_htv=None):
        demog2=self.empstats.get_demog()

        if scale_time:
            scale = self.timestep
        else:
            scale = 1.0

        min_cage = max(0,self.map_age(start))
        max_cage = self.map_age_end(end)

        scalex = demog2[min_cage:max_cage]*scale
        tyollosuus,htvosuus,tyot_osuus,kokotyo_osuus,osatyo_osuus = self.comp_employed_ratio(emp,emp_htv=emp_htv)

        htv = np.sum(scalex*htvosuus[min_cage:max_cage])
        tyolliset = np.sum(scalex*tyollosuus[min_cage:max_cage])
        tyottomat = np.sum(scalex*tyot_osuus[min_cage:max_cage])
        osatyolliset = np.sum(scalex*osatyo_osuus[min_cage:max_cage])
        kokotyollvaikutus = np.sum(scalex*kokotyo_osuus[min_cage:max_cage])
        tyot_aste = self.comp_unemployed_aggregate(emp,start=start,end=end,per_pop=False)
        haj = np.mean(np.std(tyollosuus[min_cage:max_cage]))
        elossa = np.sum(scalex)

        tyollaste = tyolliset/elossa
        osatyollaste = osatyolliset/elossa
        kokotyollaste = kokotyollvaikutus/elossa
        tyot_aste = tyottomat/(tyottomat+tyolliset)

        return htv,tyolliset,tyottomat,osatyolliset,kokotyollvaikutus,tyollaste,osatyollaste,kokotyollaste,tyot_aste

    # työllisyys


    def comp_employed_ratio_by_age(self,emp=None,grouped=False,g=0,muut=None,emp_htv=None):
        '''
        palauttaa ikärakenteen työllisyysasteesta
        '''
        if emp is None:
            if grouped:
                emp = np.squeeze(self.gempstate[:,:,g])
            else:
                emp=self.empstate

        if self.minimal:
            nn = np.sum(emp,1)
            tyoll_osuus=(emp[:,1]+emp[:,3])/nn
            htv_osuus=(emp[:,1]+0.5*emp[:,3])/nn
            tyoll_osuus = np.reshape(tyoll_osuus,(tyoll_osuus.shape[0],1))
            htv_osuus = np.reshape(htv_osuus,(htv_osuus.shape[0],1))
        elif self.fullhtv:
            if emp_htv is None: # oletuksena simuloidut henkilötyövuodet (ryhmälle g tai kaikille)
                emp_htv = self.emp_htv[:,g,:] if grouped else np.sum(self.emp_htv,axis=1)
            # työllisiksi lasketaan kokoaikatyössä olevat, osa-aikaiset, ve+työ, ve+osatyö
            # isyysvapaalla olevat jätetty pois, vaikka vapaa kestää alle 3kk
            tyoll_osuus=(emp[:,1]+emp[:,5]+emp[:,6]+emp[:,8]+emp[:,9]+emp[:,10]+emp[:,14])
            htv_osuus=(emp_htv[:,1]+emp_htv[:,8]+emp_htv[:,9]+emp_htv[:,10])

            if muut is not None:
                tyoll_osuus += muut

            nn=self.galive[:,g] if grouped else self.alive[:,0] # ryhmälle ryhmän elossa olevat
            tyoll_osuus = tyoll_osuus / nn
            htv_osuus = htv_osuus / nn

            tyoll_osuus = np.reshape(tyoll_osuus,(tyoll_osuus.shape[0],1))
            htv_osuus = np.reshape(htv_osuus,(htv_osuus.shape[0],1))
        else:
            # työllisiksi lasketaan kokoaikatyössä olevat, osa-aikaiset, ve+työ, ve+osatyö
            # isyysvapaalla olevat jätetty pois, vaikka vapaa kestää alle 3kk
            tyoll_osuus=(emp[:,1]+emp[:,5]+emp[:,6]+emp[:,8]+emp[:,9]+emp[:,10]+emp[:,14])
            htv_osuus=(emp[:,1]+0.5*emp[:,8]+emp[:,9]+0.5*emp[:,10])

            if muut is not None:
                tyoll_osuus += muut

            nn=self.galive[:,g] if grouped else self.alive[:,0] # ryhmälle ryhmän elossa olevat
            tyoll_osuus = tyoll_osuus / nn
            htv_osuus = htv_osuus / nn

            tyoll_osuus = np.reshape(tyoll_osuus,(tyoll_osuus.shape[0],1))
            htv_osuus = np.reshape(htv_osuus,(htv_osuus.shape[0],1))

        return tyoll_osuus,htv_osuus

    def comp_popemployed_ratio_by_age(self,mask=None,maxage=None):
        '''
        lasketaan työllisyysaste maskatuista alkioista
        '''

        if self.minimal:
            print('comp_popemployed_ratio_by_age not implemented')
            return 
            nn = np.sum(emp,1)
            tyoll_osuus=(emp[:,1]+emp[:,3])/nn
            htv_osuus=(emp[:,1]+0.5*emp[:,3])/nn
            tyoll_osuus = np.reshape(tyoll_osuus,(tyoll_osuus.shape[0],1))
            htv_osuus = np.reshape(htv_osuus,(htv_osuus.shape[0],1))
        else:
            # työllisiksi lasketaan kokoaikatyössä olevat, osa-aikaiset, ve+työ, ve+osatyö
            # isyysvapaalla olevat jätetty pois, vaikka vapaa kestää alle 3kk

            if maxage is not None:
                n_time = self.map_age(maxage)
            else:
                n_time = self.n_time
            tyoll_osuus = np.zeros(n_time)
            htv_osuus = np.zeros(n_time)
            nn = np.zeros(n_time)
            rw = self.get_group_rw()
            ryhma = self.infostats_group[:,0].astype(int)
            for t in range(n_time):
                for k in range(self.n_pop):
                    if not mask[t,k]:
                        w = rw[t,ryhma[k]]
                        emp = self.popempstate[t,k]
                        if emp not in (2,8,9,15,self.ABROAD): # ei eläkeläisiä, kuolleita eikä ulkomailla asuvia
                            nn[t] += w
                        if emp in set([1,10]):
                            tyoll_osuus[t] += w
                            pt_act = int(self.infostats_pop_pt_act[t,k])
                            htv_osuus[t] += self.parttime_actions[emp,pt_act]*w

            #nn=np.sum(mask,axis=1)
            tyoll_osuus = tyoll_osuus / nn
            htv_osuus = htv_osuus / nn

        return tyoll_osuus,htv_osuus       

    def comp_popemployed_ratio(self,mask=None,maxage=None):
        '''
        lasketaan työllisyysaste maskatuista alkioista
        '''
        n_time = self.map_age(maxage)
        tyoll_osuus,htv_osuus = self.comp_popemployed_ratio_by_age(mask=mask,maxage=maxage)
        # ikäkohtaisten osuuksien keskiarvo väestöllä painottaen; rivi 0 (18,0 v) ei ole tallennettu
        w = self.empstats.get_demog()[1:n_time,0]
        t = np.asarray(tyoll_osuus[1:n_time],dtype=float)
        h = np.asarray(htv_osuus[1:n_time],dtype=float)
        ok = np.isfinite(t)
        tyoll_osuus = np.sum(t[ok]*w[ok])/np.sum(w[ok])
        htv_osuus = np.sum(h[ok]*w[ok])/np.sum(w[ok])

        return tyoll_osuus,htv_osuus         

    def comp_employed_aggregate(self,emp=None,start=20,end=63.5,grouped=False,g=0,muut=None,emp_htv=None):
        if emp is None:
            if grouped:
                emp=self.gempstate[:,:,g]
            else:
                emp=self.empstate

        if self.minimal:
            nn = np.sum(emp,1)
            tyoll_osuus=(emp[:,1]+emp[:,3])/nn
            htv_osuus=(emp[:,1]+0.5*emp[:,3])/nn
        else:
            # työllisiksi lasketaan kokoaikatyössä olevat, osa-aikaiset, ve+työ, ve+osatyö ja vanhempainvapaat
            nn=self.galive[:,g] if grouped else self.alive[:,0]
            tyoll_osuus=(emp[:,1]+emp[:,5]+emp[:,6]+emp[:,8]+emp[:,9]+emp[:,10]+emp[:,14])
            if self.fullhtv:
                if emp_htv is None:
                    emp_htv=self.emp_htv[:,g,:] if grouped else np.sum(self.emp_htv,axis=1)
                htv_osuus=(emp_htv[:,1]+emp_htv[:,8]+emp_htv[:,9]+emp_htv[:,10])/nn
            else:
                htv_osuus=(emp[:,1]+0.5*emp[:,8]+emp[:,9]+0.5*emp[:,10])/nn

            if muut is not None:
                tyoll_osuus = tyoll_osuus+muut

            tyoll_osuus = tyoll_osuus/nn

        htv_osuus=self.comp_state_stats(htv_osuus,start=start,end=end)
        tyoll_osuus=self.comp_state_stats(tyoll_osuus,start=start,end=end)

        return tyoll_osuus,htv_osuus

    def comp_employment_groupstats(self,g=0,include_retwork=True,grouped=True):
        '''
        Kokoaikatyössä, osa-aikatyössä ja työttömänä olevat väestötasolla (henkilövuosia vuodessa, ei htv),
        joko ryhmälle g tai kaikille
        '''
        if grouped:
            emp=self.scale_by_group(self.gempstate,g=g,axis=2)
        else:
            emp=self.scale_by_sex(self.gempstate,axis=2)

        if include_retwork:
            kokotyossa=np.sum(emp[:,[1,9]])
            osatyossa=np.sum(emp[:,[8,10]])
        else:
            kokotyossa=np.sum(emp[:,1])
            osatyossa=np.sum(emp[:,10])

        return kokotyossa,osatyossa,np.sum(emp[:,[0,4,13]])

    def comp_employment_stats(self,scale_time=True,returns=False):
        demog2=self.empstats.get_demog()

        if scale_time:
            scale=self.timestep
        else:
            scale=1.0

        min_cage=self.map_age(self.min_age)
        max_cage=self.map_age(self.max_age)+1

        # Skaalataan elossa olevilla: demog2 on havaittu väestö, josta kuolleet on jo poistettu.
        # Jakaminen n_pop:lla vähentäisi kuolleisuuden toiseen kertaan.
        scalex = np.squeeze(demog2/np.maximum(1,self.alive)*scale)

        d = np.squeeze(demog2[min_cage:max_cage])

        self.ratiostates=self.empstate/self.alive
        self.demogstates=(self.empstate.T*scalex).T
        if self.minimal:
            self.stats_employed=self.demogstates[:,1]+self.demogstates[:,3]
            self.stats_parttime=self.demogstates[:,3]
            self.stats_unemployed=self.demogstates[:,0]
            self.stats_all = np.sum(self.demogstates,1)
        else:
            self.stats_employed=self.demogstates[:,1]+self.demogstates[:,10]+self.demogstates[:,8]+self.demogstates[:,9]+self.demogstates[:,5]+self.demogstates[:,6]+self.demogstates[:,14] # 14 = sv-päiväraha työsuhteesta, kuten comp_empratios
            self.stats_parttime=self.demogstates[:,10]+self.demogstates[:,8]
            self.stats_unemployed=self.demogstates[:,0]+self.demogstates[:,4]+self.demogstates[:,13]
            self.stats_all = np.sum(self.demogstates,1)-self.demogstates[:,15] # tila 15 = kuollut
            if self.demogstates.shape[1] > self.ABROAD: # tila 18 = ulkomailla, ei Suomen väestöä
                self.stats_all -= self.demogstates[:,self.ABROAD]

        if returns:
            return self.stats_employed,self.stats_parttime,self.stats_unemployed

    # skaalaus

    def comp_group_weights(self):
        '''
        Ryhmien suhteelliset painot (n_time,n_groups), joilla simuloitu väestö vastaa havaittua ikä-, sukupuoli- ja
        koulutusrakennetta (jälkiositus):

            rw[t,g] = (väestö[t,g]/väestö[t]) / (galive[t,g]/alive[t])

        Elossa olevien määrä ei muutu, joten kertoimella demog/alive skaalattu ryhmä g saa väestön väestö[t,g].
        Jos ryhmässä ei ole ketään simuloitua, sen väestö jaetaan saman sukupuolen muille ryhmille.
        '''
        elossa = np.asarray(self.galive,dtype=float)
        vaesto = self.empstats.get_demog_bygroup()
        tavoite = np.where(elossa>0,vaesto,0.0)
        for gr in (slice(0,3),slice(3,6)):
            jaettu = np.sum(tavoite[:,gr],axis=1,keepdims=True)
            tavoite[:,gr] *= np.where(jaettu>0,np.sum(vaesto[:,gr],axis=1,keepdims=True)/np.where(jaettu>0,jaettu,1.0),0.0)
        yht = np.sum(tavoite,axis=1,keepdims=True)
        rw = tavoite/np.where(yht>0,yht,1.0)*np.sum(elossa,axis=1,keepdims=True)/np.where(elossa>0,elossa,1.0)
        return np.where((elossa>0) & (yht>0),rw,1.0)

    def apply_group_weights(self) -> bool:
        '''
        Painottaa tulokset niin, että ryhmien (sukupuoli x koulutus) osuudet vastaavat väestöä kussakin iässä.
        Simuloinnissa koulutusryhmien osuudet ovat samat kaikenikäisillä (25-64-vuotiaiden osuudet).

        Kutsutaan load_sim():n lopuksi, joten kaikki muuttujista empstate, gempstate, galive, emp_htv ja infostats_*
        laskettavat summat ja osuudet ovat painotettuja. Tulostiedosto säilyy simuloituna (save_sim). Henkilötason
        taulukoita (pop*) ei muuteta: niitä summaavat funktiot käyttävät painoja get_pop_weights().

        - ryhmittäiset muuttujat: ryhmän paino, kokonaissummat ryhmien painotettuina summina
        - tiloittaiset muuttujat ilman ryhmätietoa: paino henkilötiedoista (save_pop), muuten tilassa olevien
          keskimääräinen paino (likimääräinen); veroissa ja tuloissa summa sovitetaan ryhmistä laskettuun summaan
        - siirtymät, muuttovirrat, lapsiperheet ja yksinhuoltajat sekä palkkiot tiloittain (rewstate) henkilötiedoista;
          siirtymän paino on henkilön paino lähtötilassa edellisellä askeleella, muuttajan paino muuttohetkellä ja
          pariskunnan paino puolisoiden painojen keskiarvo. Ilman henkilötietoja siirtymissä käytetään lähtötilan
          keskimääräistä painoa, ja muuttovirrat ja palkkiot jäävät ennalleen
        - kesto tilassa (time_in_state) henkilötiedoista. Työuran pituutta ja vanhuuseläkeiän jälkeistä työttömyyttä
          ei ole tallessa henkilöittäin, joten niiden tilakeskiarvoja korjataan henkilön tilahistoriasta lasketulla
          vastaavalla ajalla (likimääräinen)
        - ennallaan: kassanjasen ja humancapital, joista on tallessa vain kokonaissumma, sekä mallin tavoitefunktio
          (poprewstate, comp_total_reward)

        Vain v12, jonka ryhmät ovat koulutusryhmiä. Palauttaa True, jos painotus tehtiin.
        '''
        if self.group_rw is not None:
            return True
        if not self.group_scaling or self.version != 12 or self.n_groups != 6 or np.shape(self.galive) != (self.n_time,6):
            return False

        rw = self.comp_group_weights()
        vanhat = {}
        def aseta(nimi,arvo):
            vanhat[nimi] = getattr(self,nimi)
            setattr(self,nimi,arvo)
        def on(nimi,muoto):
            x = getattr(self,nimi,None)
            return x is not None and np.shape(x)[:len(muoto)] == muoto

        T,N = self.gempstate.shape[0],self.gempstate.shape[1]
        gemp0,emp0 = self.gempstate,np.asarray(self.empstate,dtype=float)
        naisia0 = np.sum(self.galive[:,3:6],axis=1)
        aseta('gempstate',gemp0*rw[:,None,:])
        aseta('empstate',emp0+np.sum(gemp0*(rw-1.0)[:,None,:],axis=2))
        aseta('galive',self.galive*rw)
        # tilassa olevien keskimääräinen paino
        fs = np.where(emp0>0,self.empstate/np.where(emp0>0,emp0,1.0),1.0)
        naiset = (np.sum(self.galive[:,3:6],axis=1)/np.maximum(1,naisia0))[:,None]

        if on('emp_htv',(T,6)):
            aseta('emp_htv',self.emp_htv*rw[:,:,None])
        if on('infostats_pt_act',(T,N,6)):
            aseta('infostats_pt_act',self.infostats_pt_act*rw[:,None,:,None])

        # rahamäärät ryhmittäin ja yhteensä; suhde = painotettu summa / simuloitu summa
        suhde = {}
        for nimi in [k for k in vars(self) if k.startswith('infostats_') and k.endswith('_group')]:
            if not on(nimi,(T,6)):
                continue
            x = getattr(self,nimi)
            aseta(nimi,x*rw)
            yht = nimi[:-len('_group')]
            if on(yht,(T,1)):
                vanha = getattr(self,yht)
                aseta(yht,vanha+np.sum(x*(rw-1.0),axis=1,keepdims=True))
                nolla = np.abs(vanha)<1e-9
                suhde[yht] = np.where(nolla,1.0,getattr(self,yht)/np.where(nolla,1.0,vanha))

        # muuttujan painotettu ja simuloitu summa tiloittain henkilötiedoista (likiarvo fs, jos niitä ei ole)
        hlot = self.save_pop and on('popempstate',(T,)) and self.popempstate.shape[1]<=len(self.infostats_group)
        if hlot:
            hw = rw[:,self.infostats_group[:self.popempstate.shape[1],0].astype(int)]
            solu = (np.arange(T)[:,None]*N+self.popempstate.astype(int)).ravel()
        def tilapaino(pop):
            '''pop: henkilötason muuttujan nimi tai taulukko (aika,henkilö)'''
            if isinstance(pop,str):
                if not hlot or not on(pop,self.popempstate.shape):
                    return fs
                pop = getattr(self,pop)
            x = np.nan_to_num(np.asarray(pop,dtype=float))
            a = np.bincount(solu,weights=x.ravel(),minlength=T*N).reshape(T,N)
            b = np.bincount(solu,weights=(x*hw).ravel(),minlength=T*N).reshape(T,N)
            return np.where(a>1e-9,b/np.where(a>1e-9,a,1.0),fs)

        # rahamäärät tiloittain
        fs_palkka = tilapaino('infostats_pop_wage')
        for nimi,yht in (('infostats_palkkatulo_emp','infostats_palkkatulo'),('infostats_tulot_netto_emp','infostats_tulot_netto'),
                         ('infostats_taxes_distrib','infostats_taxes'),('infostats_valtionvero_distrib','infostats_valtionvero'),
                         ('infostats_kunnallisvero_distrib','infostats_kunnallisvero'),('infostats_ylevero_distrib','infostats_ylevero')):
            if on(nimi,(T,N)) and yht in suhde:
                x = getattr(self,nimi)
                uusi = x*(fs_palkka if nimi=='infostats_palkkatulo_emp' else fs)
                s = np.sum(uusi,axis=1,keepdims=True)
                aseta(nimi,uusi*np.where(s>0,np.sum(x,axis=1,keepdims=True)*suhde[yht]/np.where(s>0,s,1.0),1.0))
        if 'infostats_palkkatulo_emp' in vanhat and on('infostats_palkkatulo_eielakkeella',(T,1)):
            muut = [k for k in range(N) if k not in (8,9)]
            v = np.sum(vanhat['infostats_palkkatulo_emp'][:,muut],axis=1,keepdims=True)
            u = np.sum(self.infostats_palkkatulo_emp[:,muut],axis=1,keepdims=True)
            aseta('infostats_palkkatulo_eielakkeella',self.infostats_palkkatulo_eielakkeella*np.where(v>0,u/np.where(v>0,v,1.0),1.0))
        if 'infostats_tulot_netto' in suhde and on('infostats_equivalent_income',(T,1)):
            aseta('infostats_equivalent_income',self.infostats_equivalent_income*suhde['infostats_tulot_netto'])

        # lukumäärät tiloittain
        for nimi,pop in (('infostats_puoliso','infostats_pop_puoliso'),('infostats_pinkslip','infostats_pop_pinkslip'),
                         ('stat_toe','infostats_pop_toe'),('infostats_children_under3','infostats_pop_children_under3'),
                         ('infostats_children_under7','infostats_pop_children_under7'),
                         ('infostats_children_under18','infostats_pop_children_under18')):
            if on(nimi,(T,N)):
                aseta(nimi,getattr(self,nimi)*tilapaino(pop))
        # keskiarvot tiloittain
        for nimi,pop in (('salaries_emp','infostats_pop_potential_wage'),('stat_pension','infostats_pop_pension'),
                         ('stat_paidpension','infostats_pop_paidpension')):
            if hlot and on(nimi,(T,N)) and on(pop,self.popempstate.shape):
                aseta(nimi,getattr(self,nimi)*tilapaino(pop)/np.where(fs>0,fs,1.0))
        if on('infostats_ove',(T,N)):
            if on('infostats_ove_g',(T,N,6)):
                aseta('infostats_ove',self.infostats_ove+np.sum(self.infostats_ove_g*gemp0*(rw-1.0)[:,None,:],axis=2))
            else:
                aseta('infostats_ove',self.infostats_ove*fs)
        if hlot:
            S = self.popempstate.astype(int)
            # palkkiot voivat olla negatiivisia, joten lisätään painotuksen muutos eikä käytetä summien suhdetta
            if on('rewstate',(T,N)) and on('poprewstate',S.shape):
                lisa = np.bincount(solu,weights=(np.nan_to_num(self.poprewstate.astype(float))*(hw-1.0)).ravel(),minlength=T*N)
                aseta('rewstate',self.rewstate+lisa.reshape(T,N))
            # tilakeskiarvot: kesto tilassa, työuran pituus ja työttömyys vanhuuseläkeiän jälkeen
            ika = self.min_age+np.arange(T)[:,None]*self.timestep
            tyoura = np.cumsum(np.isin(S,[1,5,6,8,9,10,14]),axis=0)
            tyoton_ra = np.cumsum(np.isin(S,[0,4,13]) & (ika>=self.min_retirementage),axis=0)
            for nimi,pop in (('time_in_state','stat_unemp_len'),('stat_tyoura',tyoura),('stat_unemp_after_ra',tyoton_ra)):
                if on(nimi,(T,N)):
                    aseta(nimi,getattr(self,nimi)*tilapaino(pop)/np.where(fs>0,fs,1.0))
        # virrat: lähtötilan paino edellisellä askeleella
        if hlot and on('siirtyneet_det',(T,N,N)):
            pari = ((np.arange(1,T)[:,None]*N+S[:-1])*N+S[1:]).ravel()
            v = np.bincount(pari,minlength=T*N*N).reshape(T,N,N)
            p = np.bincount(pari,weights=hw[:-1].ravel(),minlength=T*N*N).reshape(T,N,N)
            fs1 = np.where(v>0,p/np.maximum(1,v),1.0) # siirtyneiden keskimääräinen paino (aika,lähtötila,kohdetila)
        else:
            fs1 = np.vstack([fs[:1],fs[:-1]])[:,:,None]*np.ones(N)
        if on('siirtyneet_det',(T,N,N)):
            vanha = self.siirtyneet_det
            aseta('siirtyneet_det',vanha*fs1)
            if on('siirtyneet',(T,N)): # sama kuin siirtyneet_det:n summa kohdetilojen yli
                aseta('siirtyneet',self.siirtyneet+np.sum(vanha*(fs1-1.0),axis=2))
        elif on('siirtyneet',(T,N)):
            aseta('siirtyneet',self.siirtyneet*fs1[:,:,0])
        if on('pysyneet',(T,N)):
            aseta('pysyneet',self.pysyneet*np.einsum('tkk->tk',fs1))
        if hlot:
            # muuttajat muuttohetken painolla (tapahtumat kuten add_initial_state_v12:ssa ja add_abroad:ssa)
            ulk = S==self.ABROAD
            for nimi,m in (('stat_immigrated',(S[1:]!=15) & (S[:-1]==15)),('stat_emigrated',ulk[1:] & ~ulk[:-1]),
                           ('stat_returned',(S[1:]!=15) & ~ulk[1:] & ulk[:-1])):
                if on(nimi,(T,1)):
                    lkm = np.sum(m,axis=1)
                    aseta(nimi,getattr(self,nimi)*np.append(1.0,np.where(lkm>0,np.sum(m*hw[1:],axis=1)/np.maximum(1,lkm),1.0))[:,None])
        # yksinhuoltajat ja lapsiperheet
        if on('infostats_yksinhuoltaja',(T,1)) and on('infostats_lapsiperheita',(T,1)):
            if hlot and on('infostats_pop_puoliso',S.shape) and on('infostats_pop_children_under18',S.shape):
                paikalla = (S!=15) & (S!=self.ABROAD)
                m,n = paikalla[:,0::2],paikalla[:,1::2]
                pm,pn = self.infostats_pop_puoliso[:,0::2]>0,self.infostats_pop_puoliso[:,1::2]>0
                lapsia = self.infostats_pop_children_under18[:,0::2]>0
                wm,wn = hw[:,0::2]-1.0,hw[:,1::2]-1.0
                # samat ehdot kuin add_v12:ssa; mies on yksinhuoltaja vain, jos puoliso on kuollut
                yh = np.sum((lapsia & m & ~pm & (S[:,1::2]==15))*wm+(lapsia & n & ~pn)*wn,axis=1,keepdims=True)
                parit = np.sum((lapsia & m & pm)*np.where(n,0.5*(wm+wn),wm)+(lapsia & n & pn & (S[:,0::2]==15))*wn,axis=1,keepdims=True)
            else: # yksinhuoltajat ovat (puolison kuolemaa lukuun ottamatta) naisia; parit pysyvät ennallaan
                yh,parit = self.infostats_yksinhuoltaja*(naiset-1.0),0.0
            aseta('infostats_yksinhuoltaja',self.infostats_yksinhuoltaja+yh)
            aseta('infostats_lapsiperheita',self.infostats_lapsiperheita+yh+parit)
        if N > self.ABROAD:
            for nimi in ('stat_abroad','stat_tyoelake_abroad','stat_taxes_abroad'):
                if on(nimi,(T,1)):
                    aseta(nimi,getattr(self,nimi)*fs[:,[self.ABROAD]])
        # palkan reduktio on tilan keskiarvo, joka lasketaan ryhmien keskiarvoista
        if on('stat_wage_reduction_g',(T,N,6)) and on('stat_wage_reduction',(T,N)):
            n0 = np.maximum(1,emp0)
            ero = np.sum(self.stat_wage_reduction_g*gemp0*(rw-1.0)[:,None,:],axis=2)
            aseta('stat_wage_reduction',np.where(emp0>0,(self.stat_wage_reduction*n0+ero)/np.where(self.empstate>0,self.empstate,1.0),self.stat_wage_reduction))

        self._simuloidut = vanhat
        self.group_rw = rw
        return True

    def comp_group_weight_table(self) -> pd.DataFrame:
        '''
        Ryhmien osuudet sukupuolensa väestöstä (%) ikäluokittain simuloinnissa ja väestössä sekä niistä seuraava paino
        (väestö/simulointi). Osuudet lasketaan aina simuloiduista määristä, oli painotus päällä tai ei.
        '''
        elossa = np.asarray(self.galive if self.group_rw is None else self._simuloidut['galive'],dtype=float)
        skaala = np.sum(self.empstats.get_demog_bygroup(),axis=1,keepdims=True)/np.maximum(1,np.sum(elossa,axis=1,keepdims=True))
        sim,vaesto = elossa*skaala,self.empstats.get_demog_bygroup()
        ika = self.min_age+np.arange(self.n_time)*self.timestep
        rajat = [self.min_age]+list(range(25,81,5))+[self.max_age+1]
        rivit = {}
        for a,b in zip(rajat[:-1],rajat[1:]):
            k = (ika>=a) & (ika<b) & (np.sum(elossa,axis=1)>0)
            nimi = '{:.0f}-{:.0f}'.format(a,b-1) if b<=self.max_age else '{:.0f}-'.format(a)
            rivi = {}
            for g in range(6):
                gr = slice(0,3) if g<3 else slice(3,6)
                os = 100*np.sum(sim[k,g])/max(1e-9,np.sum(sim[k][:,gr]))
                ov = 100*np.sum(vaesto[k,g])/max(1e-9,np.sum(vaesto[k][:,gr]))
                r = '{}{}'.format('m' if g<3 else 'n',g%3)
                rivi[r+' sim'],rivi[r+' väestö'],rivi[r+' paino'] = os,ov,ov/os if os>0 else np.nan
            rivit[nimi] = rivi
        return pd.DataFrame.from_dict(rivit,orient='index')

    def remove_group_weights(self) -> bool:
        '''
        Palauttaa simuloidut arvot. Palauttaa True, jos painotus oli voimassa.
        '''
        if self.group_rw is None:
            return False
        for nimi,arvo in self._simuloidut.items():
            setattr(self,nimi,arvo)
        self.group_rw = None
        self._simuloidut = None
        return True

    def set_group_scaling(self,paalla: bool=True) -> None:
        '''
        Ryhmäpainotus päälle tai pois, vaikuttaa heti myös jo ladattuihin tuloksiin
        '''
        self.group_scaling = paalla
        if paalla:
            self.apply_group_weights()
        else:
            self.remove_group_weights()

    def get_group_rw(self) -> np.ndarray:
        '''
        Ryhmien suhteelliset painot (n_time,n_groups), ykkösiä ilman painotusta
        '''
        return np.ones((self.n_time,self.n_groups)) if self.group_rw is None else self.group_rw

    def get_pop_weights(self,rows=None) -> np.ndarray:
        '''
        Henkilöiden suhteelliset painot (aika-askeleet rows, henkilöt); käytetään kertoimen demog/alive lisäksi
        '''
        rows = np.arange(self.n_time) if rows is None else np.asarray(rows)
        if self.group_rw is None:
            return np.ones((len(rows),self.popempstate.shape[1]),dtype=np.float32)
        return self.group_rw[rows][:,self.infostats_group[:self.popempstate.shape[1],0].astype(int)].astype(np.float32)

    def get_scalex(self,gender=False,g=0):
        if gender:
            demog2=self.empstats.get_demog_bysex()
            alive_men = np.sum(self.galive[:,0:3],1)
            alive_women = np.sum(self.galive[:,3:6],1)
            scalex_men = (demog2[:,0]/np.maximum(1,alive_men))[:, None] # *self.timestep
            scalex_women = (demog2[:,1]/np.maximum(1,alive_women))[:, None]
            scalex_men[0] = scalex_men[1]
            scalex_women[0] = scalex_women[1]
            if g==0:
                return scalex_men
            else:
                return scalex_women
        else:
            demog2=self.empstats.get_demog()
            return demog2/self.alive

    def scale_by_sex(self,gemp,g=None,axis=1):
        demog2=self.empstats.get_demog_bysex()

        alive_men = np.sum(self.galive[:,0:3],1)
        alive_women = np.sum(self.galive[:,3:6],1)
        scalex_men = (demog2[:,0]/np.maximum(1,alive_men)*self.timestep)[:, None]
        scalex_women = (demog2[:,1]/np.maximum(1,alive_women)*self.timestep)[:, None]
        scalex_men[0] = scalex_men[1]
        scalex_women[0] = scalex_women[1]

        # tilastoista puuttuu 18,0 -vuotiaat. monistetaan 18,25 -vuotiaiden tiedot (kopioon, ei tallennettuihin tietoihin)
        gemp = gemp.copy()
        gemp[0,:,:] = gemp[1,:,:]

        if g is None:
            if axis==1:
                summa = np.sum(gemp[:,0:3,:],axis=1)*scalex_men+np.sum(gemp[:,3:6,:],axis=1)*scalex_women
            else:
                summa = np.sum(gemp[:,:,0:3],axis=2)*scalex_men+np.sum(gemp[:,:,3:6],axis=2)*scalex_women
        else: # a single group g
            if g in {0}:
                if axis==1:
                    summa = np.sum(gemp[:,0:3,:],axis=1)*scalex_men
                else:
                    summa = np.sum(gemp[:,:,0:3],axis=2)*scalex_men
            else:
                if axis==1:
                    summa = np.sum(gemp[:,3:6,:],axis=1)*scalex_women
                else:
                    summa = np.sum(gemp[:,:,3:6],axis=2)*scalex_women

        return summa

    def scale_by_group(self,gemp,g=None,axis=1):
        demog2=self.empstats.get_demog_bysex()

        alive_men = np.sum(self.galive[:,0:3],1)
        alive_women = np.sum(self.galive[:,3:6],1)
        scalex_men = (demog2[:,0]/np.maximum(1,alive_men)*self.timestep)[:, None]
        scalex_women = (demog2[:,1]/np.maximum(1,alive_women)*self.timestep)[:, None]
        scalex_men[0] = scalex_men[1]
        scalex_women[0] = scalex_women[1]

        # tilastoista puuttuu 18,0 -vuotiaat. monistetaan 18,25 -vuotiaiden tiedot (kopioon, ei tallennettuihin tietoihin)
        gemp = gemp.copy()
        gemp[0,:,:] = gemp[1,:,:]

        if g is None:
            if axis==1:
                summa = np.sum(gemp[:,0:3,:],axis=1)*scalex_men+np.sum(gemp[:,3:6,:],axis=1)*scalex_women
            else:
                summa = np.sum(gemp[:,:,0:3],axis=2)*scalex_men+np.sum(gemp[:,:,3:6],axis=2)*scalex_women
        else: # a single group g
            if g in {0,1,2}:
                if axis==1:
                    summa = np.squeeze(gemp[:,g,:])*scalex_men
                else:
                    summa = np.squeeze(gemp[:,:,g])*scalex_men
            else:
                if axis==1:
                    summa = np.squeeze(gemp[:,g,:])*scalex_women
                else:
                    summa = np.squeeze(gemp[:,:,g])*scalex_women

        return summa


    def scale_var_by_sex(self,var,g=None):
        demog2=self.empstats.get_demog_bysex()

        alive_men = np.sum(self.galive[:,0:3],1)
        alive_women = np.sum(self.galive[:,3:6],1)
        scalex_men = np.squeeze(demog2[:,0]/np.maximum(1,alive_men)*self.timestep)
        scalex_women = np.squeeze(demog2[:,1]/np.maximum(1,alive_women)*self.timestep)

        if g is None:
            summa = np.sum(var[:,0:3],axis=1)*scalex_men+np.sum(var[:,3:6],axis=1)*scalex_women
        else: # a single group g
            summa = var[:,g]*(scalex_men if g<3 else scalex_women)

        return summa    

    def comp_genders(self,scale_time=True):
        demog2=self.empstats.get_demog_bysex()

        if scale_time:
            scale=self.timestep
        else:
            scale=1.0

        start=self.min_age
        end=self.max_age
        min_cage=self.map_age(start)
        max_cage=self.map_age(end)+2

        scalex=demog2[min_cage:max_cage]/self.alive*scale
        scalex2=demog2[min_cage:max_cage]*scale

        alive_men = np.sum(self.galive[min_cage:max_cage,0:3],1)
        alive_women = np.sum(self.galive[min_cage:max_cage,3:6],1)
        scalex_men = np.squeeze(demog2[min_cage:max_cage,0]/np.maximum(1,alive_men)*self.timestep)
        scalex_women = np.squeeze(demog2[min_cage:max_cage,1]/np.maximum(1,alive_women)*self.timestep)
        
        women = np.sum(np.sum(self.galive[min_cage:max_cage,3:6],axis=1)*scalex_women)
        men = np.sum(np.sum(self.galive[min_cage:max_cage,0:3],axis=1)*scalex_men)

        return women,men

    def comp_children(self,scale_time=True):
        demog2=self.empstats.get_demog()

        if scale_time:
            scale=self.timestep
        else:
            scale=1.0

        start = self.min_age
        end = min(75,self.max_age)
        min_cage = self.map_age(start)
        max_cage = self.map_age(end)+1 # kiinteä yläraja 75,0 v; vertailudata (naiset_in) on rajattu tähän

        scalex = demog2[min_cage:max_cage]/self.alive[min_cage:max_cage]

        c3 = self.children_in_finland(self.infostats_children_under3)[min_cage:max_cage,None] * scalex * scale * 0.5
        c7 = self.children_in_finland(self.infostats_children_under7)[min_cage:max_cage,None] * scalex * scale * 0.5
        c18 = self.children_in_finland(self.infostats_children_under18)[min_cage:max_cage,None] * scalex * scale * 0.5
        
        w = np.sum(self.galive[min_cage:max_cage,3:6],axis=1,keepdims=True)*scalex # eri ikäisiä naisia kvartaalilla
        naiset_in = np.array([0.005727417359024218,0.01059128848986463,0.01890046459242574,0.02426763737216155,0.03430309811874956,0.04005336001334001,0.04828193258133925,0.0616650502143103,0.06816135422294255,0.08110212638514526,0.08670537010159651,0.09630583689479538,0.1017242873234555,0.1049780682386882,0.09842716448625606,0.0926950575069941,0.08550675779214809,0.07716610533218086,0.06553524804177546,0.05361265498076101,0.04137449445721435,0.03453863465866466,0.02571906863491097,0.01716422485134555,0.01061106141460255,0.007058537179019107,0.00411962160512664,0.002444757874941232,0.001108792068875555,0.000507964152244113,0.0002458210422812193,0.0001691474966170501,0.0001316872427983539,3.270538984824699e-05,0.0,3.007066606525334e-05,6.002400960384154e-05,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0])
        # naisten määrä ikävuotta kohti neljännesten keskiarvona; rivi 0 (18,0 v) ei ole tallennettu
        w2 = w[:,0].copy()
        w2[0] = w2[1]
        w_year = np.array([np.mean(w2[4*k:4*k+4]) for k in range(naiset_in.shape[0])])
        c_vrt = w_year[:,None] * naiset_in[:,None]

        return c3,c7,c18,c_vrt

    def comp_participants(self,scale=True,include_retwork=True,grouped=False,g=0,lkm=False,emp_htv=None):
        '''
        Laske henkilöiden lkm / htv

        scalex olettaa, että naisia & miehiä yhtä paljon. Tämän voisi tarkentaa.
        '''

        q={}
        if self.version in self.undersevenmodels:
            print('version 6')
            demog2=self.empstats.get_demog()
            scalex = np.squeeze(demog2/self.alive*self.timestep)
            scalex_lkm = np.squeeze(demog2/self.alive*self.timestep)
            scalex_lapset = np.squeeze(demog2/self.alive*self.timestep)
            if lkm:
                osa_aika_kerroin=1.0
            else:
                osa_aika_kerroin=0.5
                
            retage=self.map_age(self.min_retirementage)
            if grouped:
                emp = np.squeeze(self.gempstate[:,:,g])
            else:
                emp=self.empstate

            aikuisia = np.sum(np.sum(emp,axis=1)*scalex)
            työikäisiä = np.sum(np.sum(emp[self.map_age(18):self.map_age(63),:],axis=1)*scalex[self.map_age(18):self.map_age(63)])
            eläkkeellä = np.sum(np.sum(emp[:,2],axis=1)*scalex)
            # tässä scalex on timestep*aikuisten lkm. infostats_children_under18 sisältää lasten määrän per naiset ja miehet
            lapsia = np.sum(np.sum(self.infostats_children_under18,axis=1)*scalex_lapset)*0.5 # lapset lasketaan sekä isälle että äidille
            if lkm or True:
                q[self.labels['yhteensä']] = aikuisia + lapsia
                q[self.labels['aikuisia']] = aikuisia
                q[self.labels['lapsia']] = lapsia
            q[self.labels['työikäisiä 18-62']] = työikäisiä
            q[self.labels['eläkkeellä']] = eläkkeellä + np.sum(emp[:retage,3]*scalex_lkm[:retage])
            q[self.labels['vanhuuseläkkeellä']] = eläkkeellä
            q[self.labels['työssä ja eläkkeellä']] = osa_aika_kerroin*np.sum(osa_aika_kerroin*emp[:,8]*scalex_lkm)+np.sum(emp[:,9]*scalex_lkm)
            q[self.labels.get('työssä yli 63v','työssä yli 63v')] = np.sum(np.sum(emp[self.map_age(63):,[1,9]],axis=1)*scalex_lkm[self.map_age(63):])+osa_aika_kerroin*np.sum(np.sum(emp[self.map_age(63):,[8,10]],axis=1)*scalex_lkm[self.map_age(63):])
            if include_retwork:
                q[self.labels['palkansaajia']] = np.sum((emp[:,1]+osa_aika_kerroin*emp[:,10]+osa_aika_kerroin*emp[:,8]+emp[:,9])*scalex)
            else:
                q[self.labels['palkansaajia']] = np.sum((emp[:,1]+osa_aika_kerroin*emp[:,10])*scalex)
            q[self.labels['osaaikatyössä']] = osa_aika_kerroin*np.sum((emp[:,8]+emp[:,10])*scalex_lkm)
            q[self.labels['kokoaikatyössä']] = np.sum((emp[:,1]+emp[:,9])*scalex_lkm)
            if lkm:
                q[self.labels['ansiosidonnaisella']] = np.sum((emp[:,0]+emp[:,4])*scalex_lkm)
                q[self.labels['tmtuella']] = np.sum(emp[:,13]*scalex_lkm)
                q[self.labels['isyysvapaalla']] = np.sum(np.sum(emp[:,self.fatherleave_states],axis=1)*scalex_lkm) # v12: myös ilman työsuhdetta (19)
                q[self.labels['kotihoidontuella']] = np.sum(emp[:,7]*scalex_lkm)
                q[self.labels['työkyvyttömyyseläke']] = np.sum(emp[:retage,3]*scalex_lkm[:retage])
                q[self.labels['svpäiväraha']] = osa_aika_kerroin*np.sum(emp[:,14]*scalex_lkm)
                q[self.labels['vanhempainvapaalla']] = np.sum(np.sum(emp[:,self.motherleave_states],axis=1)*scalex_lkm)
                q[self.labels['opiskelijoita']] = np.sum(np.sum(emp[:,self.student_states],axis=1)*scalex_lkm)
                q[self.labels['ovella']] = np.sum(np.sum(self.infostats_ove,axis=1)*scalex)
                q[self.labels['pareja']] = np.sum(np.sum(self.infostats_puoliso,axis=1)*scalex)/2
        elif self.version in self.recentmodels:
            demog2=self.empstats.get_demog()
            scalex_lapset = np.squeeze(demog2/self.alive*self.timestep)
            scalex = np.squeeze(demog2/self.alive*self.timestep)

            retage=self.map_age(self.min_retirementage)
            kaikkitilat = self.resident_states()
            if lkm:
                if grouped:
                    emp = self.scale_by_sex(self.gempstate[:,:,g],g=g,axis=2)
                else:
                    emp = self.scale_by_sex(self.gempstate[:,:,:],axis=2)
            else:
                if grouped:
                    emp = self.scale_by_sex(self.emp_htv[:,g,:],g=g,axis=1)
                else:
                    emp = self.scale_by_sex(self.emp_htv[:,:,:],axis=1)

            aikuisia = np.sum(emp[:,kaikkitilat]) # np.sum(np.sum(emp,axis=1)*scalex)
            lapsia = np.sum(self.children_in_finland(self.infostats_children_under18)*scalex_lapset)*0.5 # lasketaan kerran kummallekin vanhemlla, siksi kerroin 0,5
            if lkm:
                q[self.labels['yhteensä']] = aikuisia + lapsia
                q[self.labels['aikuisia']] = aikuisia
                q[self.labels['lapsia']] = lapsia
                q[self.labels['työikäisiä 18-62']] = np.sum(emp[self.map_age(18):self.map_age(63),kaikkitilat])

            tyolliset = self.employed_states(lkm)
            q[self.labels['työllisiä 18-62']] = np.sum(emp[self.map_age(18):self.map_age(63),tyolliset])
            q[self.labels['työllisiä']] = np.sum(emp[:,tyolliset]) 
            q[self.labels['työssä 63+']] = np.sum(emp[self.map_age(63):,[1,8,9,10]]) 
            q[self.labels['työssä ja eläkkeellä']] = np.sum(emp[:,[8,9]]) 
            if lkm:
                q[self.labels['eläkkeellä']] = np.sum(emp[:,[2,3,8,9]])
                q[self.labels['vanhuuseläkkeellä']] = np.sum(emp[retage:,[2,3,8,9]])

            if include_retwork:
                q[self.labels['palkansaajia']] = np.sum(emp[:,[1,8,9,10]]) 
            else:
                q[self.labels['palkansaajia']] = np.sum(emp[:,[1,10]]) 

            q[self.labels['osaaikatyössä']] = np.sum(emp[:,[8,10]]) 
            q[self.labels['kokoaikatyössä']] = np.sum(emp[:,[1,9]]) 
            if lkm:
                q[self.labels['ansiosidonnaisella']] = np.sum(emp[:,[0,4]]) 
                q[self.labels['tmtuella']] = np.sum(emp[:,13]) 
                q[self.labels['isyysvapaalla']] = np.sum(emp[:,self.fatherleave_states]) # v12: myös ilman työsuhdetta (19)
                q[self.labels['kotihoidontuella']] = np.sum(emp[:,7]) 
                q[self.labels['työkyvyttömyyseläke']] = np.sum(emp[:retage,3]) 
                q[self.labels['svpäiväraha']] = np.sum(emp[:,self.sickleave_states]) # v12: myös ilman työsuhdetta (17)
                q[self.labels['vanhempainvapaalla']] = np.sum(emp[:,self.motherleave_states]) 
                q[self.labels['opiskelijoita']] = np.sum(emp[:,self.student_states]) 
                q[self.labels['ovella']] = np.sum(np.sum(self.infostats_ove,axis=1)*scalex) 
                q[self.labels['pareja']] = np.sum(np.sum(self.infostats_puoliso,axis=1)*scalex)/2            
                q[self.labels['yksinhuoltajia']] = np.sum(np.sum(self.infostats_yksinhuoltaja,axis=1)*scalex)
                q[self.labels['lapsiperheitä']] = np.sum(np.sum(self.infostats_lapsiperheita,axis=1)*scalex)                
                q[self.labels['kuolleet 65-70']] = np.sum(emp[self.map_age(65):self.map_age(70),15])
                q[self.labels['outsider 65-70']] = np.sum(emp[self.map_age(65):self.map_age(70),11])
                if not grouped:
                    q.update(self.comp_immigrant_counts(emp,kaikkitilat))
        else: # FIXME
            scalex = np.squeeze(demog2/self.alive*self.timestep)
            q[self.labels['yhteensä']] = np.sum(np.sum(self.empstate[:,:],1)*scalex)
            q[self.labels['palkansaajia']] = np.sum((self.empstate[:,1])*scalex)
            q[self.labels['ansiosidonnaisella']] = np.sum((self.empstate[:,0])*scalex)
            q[self.labels['tmtuella']] = np.sum(self.empstate[:,1]*0)
            q[self.labels['isyysvapaalla']] = np.sum(self.empstate[:,1]*0)
            q[self.labels['kotihoidontuella']] = np.sum(self.empstate[:,1]*0)
            q[self.labels['vanhempainvapaalla']] = np.sum(self.empstate[:,1]*0)

        return q

    def comp_participants_by_group(self,scale=True,include_retwork=True,g=0,lkm=False,emp_htv=None):
        '''
        Laske henkilöiden lkm / htv

        scalex olettaa, että naisia & miehiä yhtä paljon. Tämän voisi tarkentaa.

        vain uusille malleille
        '''
        q={}

        # elif self.version in set([7,8,9,10,11]):
        retage=self.map_age(self.min_retirementage)
        kaikkitilat = self.resident_states()
        if lkm:
            emp = self.scale_by_group(self.gempstate,g=g,axis=2)
        else:
            emp = self.scale_by_group(self.emp_htv,g=g,axis=1)

        aikuisia = np.sum(emp[:,kaikkitilat]) # np.sum(np.sum(emp,axis=1)*scalex)
        if lkm:
            q[self.labels['yhteensä']] = None
            q[self.labels['aikuisia']] = aikuisia
            q[self.labels['lapsia']] = None
            q[self.labels['työikäisiä 18-62']] = np.sum(emp[self.map_age(18):self.map_age(63),kaikkitilat])
            q[self.labels.get('työikäisiä 18-65','työikäisiä 18-65')] = np.sum(emp[self.map_age(18):self.map_age(65),kaikkitilat])

        tyolliset = self.employed_states(lkm)
        q[self.labels['työllisiä 18-62']] = np.sum(emp[self.map_age(18):self.map_age(63),tyolliset])
        q[self.labels.get('työllisiä 18-65','työllisiä 18-65')] = np.sum(emp[self.map_age(18):self.map_age(65),tyolliset]) # nimikettä ei ole Labels-sanakirjassa
        q[self.labels['työllisiä']] = np.sum(emp[:,tyolliset]) 
        q[self.labels['työssä 63+']] = np.sum(emp[self.map_age(63):,[1,8,9,10]]) 
        q[self.labels.get('työssä 65+','työssä 65+')] = np.sum(emp[self.map_age(65):,[1,8,9,10]]) 
        q[self.labels['työssä ja eläkkeellä']] = np.sum(emp[:,[8,9]]) 
        if lkm:
            q[self.labels['eläkkeellä']] = np.sum(emp[:,[2,3,8,9]])
            q[self.labels['vanhuuseläkkeellä']] = np.sum(emp[retage:,[2,3,8,9]])

        if include_retwork:
            q[self.labels['palkansaajia']] = np.sum(emp[:,[1,8,9,10]]) 
        else:
            q[self.labels['palkansaajia']] = np.sum(emp[:,[1,10]]) 

        q[self.labels['osaaikatyössä']] = np.sum(emp[:,[8,10]]) 
        q[self.labels['kokoaikatyössä']] = np.sum(emp[:,[1,9]]) 
        if lkm:
            q[self.labels['ansiosidonnaisella']] = np.sum(emp[:,[0,4]]) 
            q[self.labels['tmtuella']] = np.sum(emp[:,13]) 
            q[self.labels['isyysvapaalla']] = np.sum(emp[:,self.fatherleave_states]) # v12: myös ilman työsuhdetta (19)
            q[self.labels['kotihoidontuella']] = np.sum(emp[:,7]) 
            q[self.labels['työkyvyttömyyseläke']] = np.sum(emp[:retage,3]) 
            q[self.labels['svpäiväraha']] = np.sum(emp[:,self.sickleave_states]) # v12: myös ilman työsuhdetta (17)
            q[self.labels['vanhempainvapaalla']] = np.sum(emp[:,self.motherleave_states]) 
            q[self.labels['opiskelijoita']] = np.sum(emp[:,self.student_states]) 
            q[self.labels['ovella']] = None # np.sum(np.sum(self.infostats_ove_g,axis=1)*scalex)  # FIXME
            q[self.labels['pareja']] = None
            q[self.labels['yksinhuoltajia']] = None # np.sum(np.sum(self.infostats_yksinhuoltaja,axis=1)*scalex)
            q[self.labels['lapsiperheitä']] = None
            q[self.labels['kuolleet 65-70']] = np.sum(emp[self.map_age(65):self.map_age(70),15])
            q[self.labels['outsider 65-70']] = np.sum(emp[self.map_age(65):self.map_age(70),11])

        return q
    
    def comp_participants_by_sex(self,scale=True,include_retwork=True,g=0,lkm=False,emp_htv=None):
        '''
        Laske henkilöiden lkm / htv

        scalex olettaa, että naisia & miehiä yhtä paljon. Tämän voisi tarkentaa.

        vain uusille malleille
        '''
        q={}

        # elif self.version in set([7,8,9,10,11]):
        retage=self.map_age(self.min_retirementage)
        kaikkitilat = self.resident_states()
        if lkm:
            emp = self.scale_by_sex(self.gempstate,g=g,axis=2)
        else:
            emp = self.scale_by_sex(self.emp_htv,g=g,axis=1)

        aikuisia = np.sum(emp[:,kaikkitilat]) # np.sum(np.sum(emp,axis=1)*scalex)
        if lkm:
            q[self.labels['yhteensä']] = None
            q[self.labels['aikuisia']] = aikuisia
            q[self.labels['lapsia']] = None
            q[self.labels['työikäisiä 18-62']] = np.sum(emp[self.map_age(18):self.map_age(63),kaikkitilat])
            q[self.labels.get('työikäisiä 18-65','työikäisiä 18-65')] = np.sum(emp[self.map_age(18):self.map_age(65),kaikkitilat])

        tyolliset = self.employed_states(lkm)
        q[self.labels['työllisiä 18-62']] = np.sum(emp[self.map_age(18):self.map_age(63),tyolliset])
        q[self.labels.get('työllisiä 18-65','työllisiä 18-65')] = np.sum(emp[self.map_age(18):self.map_age(65),tyolliset]) # nimikettä ei ole Labels-sanakirjassa
        q[self.labels['työllisiä']] = np.sum(emp[:,tyolliset]) 
        q[self.labels['työssä 63+']] = np.sum(emp[self.map_age(63):,[1,8,9,10]]) 
        q[self.labels.get('työssä 65+','työssä 65+')] = np.sum(emp[self.map_age(65):,[1,8,9,10]]) 
        q[self.labels['työssä ja eläkkeellä']] = np.sum(emp[:,[8,9]]) 
        if lkm:
            q[self.labels['eläkkeellä']] = np.sum(emp[:,[2,3,8,9]])
            q[self.labels['vanhuuseläkkeellä']] = np.sum(emp[retage:,[2,3,8,9]])

        if include_retwork:
            q[self.labels['palkansaajia']] = np.sum(emp[:,[1,8,9,10]]) 
        else:
            q[self.labels['palkansaajia']] = np.sum(emp[:,[1,10]]) 

        q[self.labels['osaaikatyössä']] = np.sum(emp[:,[8,10]]) 
        q[self.labels['kokoaikatyössä']] = np.sum(emp[:,[1,9]]) 
        if lkm:
            q[self.labels['ansiosidonnaisella']] = np.sum(emp[:,[0,4]]) 
            q[self.labels['tmtuella']] = np.sum(emp[:,13]) 
            q[self.labels['isyysvapaalla']] = np.sum(emp[:,self.fatherleave_states]) # v12: myös ilman työsuhdetta (19)
            q[self.labels['kotihoidontuella']] = np.sum(emp[:,7]) 
            q[self.labels['työkyvyttömyyseläke']] = np.sum(emp[:retage,3]) 
            q[self.labels['svpäiväraha']] = np.sum(emp[:,self.sickleave_states]) # v12: myös ilman työsuhdetta (17)
            q[self.labels['vanhempainvapaalla']] = np.sum(emp[:,self.motherleave_states]) 
            q[self.labels['opiskelijoita']] = np.sum(emp[:,self.student_states]) 
            q[self.labels['ovella']] = None # np.sum(np.sum(self.infostats_ove_g,axis=1)*scalex)  # FIXME
            q[self.labels['pareja']] = None
            q[self.labels['yksinhuoltajia']] = None # np.sum(np.sum(self.infostats_yksinhuoltaja,axis=1)*scalex)
            q[self.labels['lapsiperheitä']] = None
            q[self.labels['kuolleet 65-70']] = np.sum(emp[self.map_age(65):self.map_age(70),15])
            q[self.labels['outsider 65-70']] = np.sum(emp[self.map_age(65):self.map_age(70),11])

        return q

    def comp_state_stats(self,state,start=20,end=63.5):

        min_cage=self.map_age(start)
        max_cage=self.map_age_end(end)
        demog2 = np.squeeze(self.empstats.get_demog())
        vaikutus = np.sum(demog2[min_cage:max_cage]*state[min_cage:max_cage])/np.sum(demog2[min_cage:max_cage])

        return vaikutus

    @simuloiduin_painoin
    def get_vanhempainvapaat(self,skip=4,show=False,all=True,csv=None):
        '''
        Laskee vanhempainvapaalla olevien määrän outsider-mallia (Excel) varten, ilman työvoimassa olevia vanhempainvapailla olevia
        '''

        alive = np.zeros((self.galive.shape[0],1))
        alive[:,0] = np.sum(self.galive[:,0:3],1)
        ulkopuolella_m = np.sum(self.gempstate[:,7,0:3],axis=1)[:,None]/alive
        tyovoimassa_m = np.sum(self.gempstate[:,6,0:3],axis=1)[:,None]/alive

        alive[:,0] = np.sum(self.galive[:,3:6],1)
        ulkopuolella_n=np.sum(self.gempstate[:,7,3:6],axis=1)[:,None]/alive
        tyovoimassa_n= np.sum(self.gempstate[:,5,3:6],axis=1)[:,None]/alive

        if show:
            m,n=ulkopuolella_m[::skip],ulkopuolella_n[::skip]
            print('ulkopuolella_m=[',end='')
            for k in range(1,42):
                print('{},'.format(m[k,0]),end='')
            print(']')
            print('ulkopuolella_n=[',end='')
            for k in range(1,42):
                print('{},'.format(n[k,0]),end='')
            print(']')
            m,n=tyovoimassa_m[::skip],tyovoimassa_n[::skip]
            print('tyovoimassa_m=[',end='')
            for k in range(1,42):
                print('{},'.format(m[k,0]),end='')
            print(']')
            print('tyovoimassa_n=[',end='')
            for k in range(1,42):
                print('{},'.format(n[k,0]),end='')
            print(']')
            
        if csv is not None:
            n=ulkopuolella_m[::skip].shape[0]
            x = np.linspace(self.min_age,self.min_age+n-1,n).reshape(-1,1)
            df = pd.DataFrame(np.hstack([x,ulkopuolella_m[::skip],ulkopuolella_n[::skip],tyovoimassa_m[::skip],tyovoimassa_n[::skip]]), 
                columns = ['ikä','ulkopuolella_m','ulkopuolella_n','tyovoimassa_m','tyovoimassa_n'])
            df.to_csv(csv, sep=";", decimal=",")
            
        
        return ulkopuolella_m[::skip],ulkopuolella_n[::skip],tyovoimassa_m,tyovoimassa_n

    @simuloiduin_painoin
    def get_muut(self,skip=4,show=False,csv=None):
        def get_apu(datax,skip=4):
            retu = datax[::skip]
            retu[0,:] = datax[1,:]
            return retu
        '''
        Laskee vanhempainvapaalla olevien määrän outsider-mallia (Excel) varten, ilman työvoimassa olevia vanhempainvapailla olevia
        '''

        alive = np.zeros((self.galive.shape[0],1))
        alive[:,0] = np.sum(self.galive[:,0:3],1)
        muut_m = np.sum(self.gempstate[:,0,0:3]+self.gempstate[:,1,0:3]+self.gempstate[:,4,0:3]
            +self.gempstate[:,10,0:3]+self.gempstate[:,13,0:3],axis=1)[:,None]/alive
        opisk_m = np.sum(self.gempstate[:,12,0:3],axis=1)[:,None]/alive
        svpaivaraha_m = np.sum(self.gempstate[:,14,0:3],axis=1)[:,None]/alive

        alive[:,0] = np.sum(self.galive[:,3:6],1)
        muut_n = np.sum(self.gempstate[:,0,3:6]+self.gempstate[:,1,3:6]+self.gempstate[:,4,3:6]
            +self.gempstate[:,10,3:6]+self.gempstate[:,13,3:6],axis=1)[:,None]/alive
        opisk_n = np.sum(self.gempstate[:,12,3:6],axis=1)[:,None]/alive
        svpaivaraha_n = np.sum(self.gempstate[:,14,3:6],axis=1)[:,None]/alive

        if show:
            #m,n=muut_m[::skip],muut_n[::skip]
            m,n=get_apu(muut_m,skip),get_apu(muut_n,skip)
            print('muut_m=[',end='')
            for k in range(0,53):
                print('{},'.format(m[k,0]),end='')
            print(']')
            print('muut_n=[',end='')
            for k in range(0,53):
                print('{},'.format(n[k,0]),end='')
            print(']')
            #m,n=opisk_m[::skip],opisk_n[::skip]
            m,n=get_apu(opisk_m,skip),get_apu(opisk_n,skip)
            print('opisk_m=[',end='')
            for k in range(0,53):
                print('{},'.format(m[k,0]),end='')
            print(']')
            print('opisk_n=[',end='')
            for k in range(1,53):
                print('{},'.format(n[k,0]),end='')
            print(']')

        # työvoiman ulkopuolella: kotihoidontuki ja (v12) vanhempainvapaat ja sairauspäiväraha ilman työsuhdetta
        # (16, 19, 17); Tilastokeskus luokittelee ne työvoiman ulkopuolisiksi, mutta mallissa ne eivät ole tilassa 11
        ulko_tilat = [7]+[t for t in (self.motherleave_nonwork_state,self.fatherleave_nonwork_state,self.sickleave_nonwork_state)
                          if t is not None]
        alive = np.zeros((self.galive.shape[0],1))
        alive[:,0] = np.sum(self.galive[:,0:3],1)
        ulkopuolella_m = np.sum(self.gempstate[:,ulko_tilat,0:3],axis=(1,2))[:,None]/alive # kht + vv ilman työsuhdetta
        tyovoimassa_m = np.sum(self.gempstate[:,6,0:3],axis=1)[:,None]/alive # isyysvapaa työsuhteesta

        alive[:,0] = np.sum(self.galive[:,3:6],1)
        ulkopuolella_n = np.sum(self.gempstate[:,ulko_tilat,3:6],axis=(1,2))[:,None]/alive # kht + vv ilman työsuhdetta
        tyovoimassa_n = np.sum(self.gempstate[:,5,3:6],axis=1)[:,None]/alive # äitiysvapaa työsuhteesta

        if show:
            m,n=get_apu(ulkopuolella_m,skip),get_apu(ulkopuolella_n,skip)
            print('ulkopuolella_m=[',end='')
            for k in range(0,42):
                print('{},'.format(m[k,0]),end='')
            print(']')
            print('ulkopuolella_n=[',end='')
            for k in range(0,42):
                print('{},'.format(n[k,0]),end='')
            print(']')
            m,n=get_apu(tyovoimassa_m,skip),get_apu(tyovoimassa_n,skip)
            print('tyovoimassa_m=[',end='')
            for k in range(0,42):
                print('{},'.format(m[k,0]),end='')
            print(']')
            print('tyovoimassa_n=[',end='')
            for k in range(0,42):
                print('{},'.format(n[k,0]),end='')
            print(']')
            
        if csv is not None:
            n=muut_m[::skip].shape[0]
            x = np.linspace(self.min_age,self.min_age+n-1,n).reshape(-1,1)
            df = pd.DataFrame(np.hstack([x,get_apu(muut_m,skip),get_apu(muut_n,skip),get_apu(opisk_m,skip),get_apu(opisk_n,skip),get_apu(svpaivaraha_m,skip),get_apu(svpaivaraha_n,skip),
                get_apu(ulkopuolella_m,skip),get_apu(ulkopuolella_n,skip),get_apu(tyovoimassa_m,skip),get_apu(tyovoimassa_n,skip),get_apu(svpaivaraha_m,skip),get_apu(svpaivaraha_n,skip)]), 
                columns = ['ikä','muut_m','muut_n','opisk_m','opisk_n','svpaivaraha_m','svpaivaraha_n','vv_ulkopuolella_m','vv_ulkopuolella_n','vv_tyovoimassa_m','vv_tyovoimassa_n','sv_tyovoimassa_m','sv_tyovoimassa_n'])
            df.to_csv(csv, sep=";", decimal=",",index=False)
        
        return get_apu(muut_m,skip),get_apu(muut_n,skip)

    def comp_L2error(self):

        tyollisyysaste_m,osatyoaste_m,tyottomyysaste_m,ka_tyottomyysaste=self.comp_gempratios(gender='men',unempratio=False)
        tyollisyysaste_w,osatyoaste_w,tyottomyysaste_w,ka_tyottomyysaste=self.comp_gempratios(gender='women',unempratio=False)
        emp_statsratio_m=self.empstats.emp_stats(g=1)[:-1]*100
        emp_statsratio_w=self.empstats.emp_stats(g=2)[:-1]*100
        unemp_statsratio_m=self.empstats.unemp_stats(g=1)[:-1]*100
        unemp_statsratio_w=self.empstats.unemp_stats(g=2)[:-1]*100

        w1=1.0
        w2=3.0

        L2= w1*np.sum(np.abs(emp_statsratio_m-tyollisyysaste_m[:-1])**2)+\
            w1*np.sum(np.abs(emp_statsratio_w-tyollisyysaste_w[:-1])**2)+\
            w2*np.sum(np.abs(unemp_statsratio_m-tyottomyysaste_m[:-1])**2)+\
            w2*np.sum(np.abs(unemp_statsratio_w-tyottomyysaste_w[:-1])**2)
        L2=L2/self.n_pop

        print('L2 error {}'.format(L2))

        return L2

    def comp_budgetL2error(self,ref_muut,scale=1):

        q=self.comp_budget()
        muut=q['muut tulot']
        L2=-((ref_muut-muut)/scale)**2

        print(f'L2 error {L2} (muut {muut} muut_ref {ref_muut})')

        return L2

    def optimize_scale(self,target,averaged=scale_error):
        opt=scipy.optimize.least_squares(self.scale_error,0.20,bounds=(-1,1),kwargs={'target':target,'averaged':averaged})

        return opt['x']

    def optimize_logutil(self,target,source):
        '''
        analytical compensated consumption
        does not implement final reward, hence duration 110 y
        '''
        n_time=110
        gy = np.empty(n_time)
        g=1
        gx = np.empty(n_time)
        for t in range(0,n_time):
            gx[t] = g
            g*=self.gamma

        for t in range(1,n_time):
            gy[t] = np.sum(gx[0:t])

        gf = np.mean(gy[1:])/10
        lx=(target-source)
        opt = np.exp(lx/gf)-1.0


    def min_max(self):
        min_wage = np.min(self.infostats_pop_wage)
        max_wage = np.max(self.infostats_pop_wage)
        max_pension = np.max(self.infostats_pop_pension)
        min_pension = np.min(self.infostats_pop_pension)
        print(f'min wage {min_wage} max wage {max_wage}')
        print(f'min pension {min_pension} max pension {max_pension}')

    def map_age(self,age,start_zero=False):
        if start_zero:
            return round((age)*self.inv_timestep)
        else:
            return round((age-self.min_age)*self.inv_timestep)

    def map_age_end(self,end):
        '''
        Ikävälin loppurajan (poissuljettu) rivi-indeksi: kokonaisluku end tarkoittaa,
        että koko ikävuosi end on mukana (esim. 20-64 sisältää iät 64,0-64,75)
        '''
        if float(end).is_integer():
            return self.map_age(end+1)
        return self.map_age(end)+1

    def map_t_to_age(self,t):
        return self.min_age+t/self.inv_timestep

    def episodestats_exit(self):
        plt.close(self.episode_fig)

    def comp_pop_takuuelake(self):
        takuuelake = np.sum(self.infostats_pop_takuuelake,axis=0)
        kansanelake = np.sum(self.infostats_pop_kansanelake,axis=0)
        suhde_plus = 0
        n_plus = 0
        n_minus = 0
        for k in range(self.n_pop):
            for t in range(self.n_time):
                if self.infostats_pop_takuuelake[t,k]>0 and self.infostats_pop_kansanelake[t,k]>0:
                    suhde_plus += self.infostats_pop_takuuelake[t,k]/np.maximum(1.0,self.infostats_pop_kansanelake[t,k])
                    n_plus += 1
                elif self.infostats_pop_takuuelake[t,k]>0:
                    n_minus += 1

        suhde_plus = suhde_plus/max(1.0,n_plus)

        lkm_takuuelake = np.sum(self.infostats_pop_takuuelake>0)
        lkm_kansanelake = np.sum(self.infostats_pop_kansanelake>0)
        return suhde_plus,n_minus,lkm_takuuelake,lkm_kansanelake

    def comp_annual_irr(self,npv,premium,pension,doprint=False):
        k=0
        max_npv=int(np.ceil(npv))
        cashflow=-premium+pension
        
        if np.abs(np.sum(premium))<1e-6 or np.abs(np.sum(pension))<1e-6:
            if np.abs(np.sum(premium))<1e-6 and np.abs(np.sum(pension))>1e-6:
                irri=1.0*100
            elif np.abs(np.sum(pension))<1e-6 and np.abs(np.sum(premium))>1e-6:
                irri=-1.0*100
            else:
                irri = np.nan
        else:
            x = np.zeros(cashflow.shape[0]+max_npv)
        
            eind = np.zeros(max_npv+1)

            el=1
            for k in range(max_npv+1):
                eind[k] = el
                el=el*self.elakeindeksi

            x[:cashflow.shape[0]] = cashflow
            if npv>0:
                x[cashflow.shape[0]-1:] = cashflow[-2]*eind[:max_npv+1]

            y = np.zeros(int(np.ceil(x.shape[0]/4)))
            for k in range(y.shape[0]):
                y[k] = np.sum(x[4*k:4*k+4])
            irri = npf.irr(y)*100

        #if np.isnan(irri):
        #    if np.sum(pension)<0.1 and np.sum(empstate[0:self.map_age(63)] ==15)>0: # vain maksuja, joista ei saa tuottoja, joten tappio 100%
        #        irri=-100

        if doprint:
            if irri<0.01 and doprint:
                print('---------\nirri {}\nnpv {}\nx {}\ny {}\nprem {}\npens {}\nemps {}\n---------\n'.format(irri,npv,x,y,premium,pension,empstate))

            if irri>100 and doprint:
                print('---------\nirri {}\nnpv {}\nx {}\ny {}\nprem {}\npens {}\nemps {}\n---------\n'.format(irri,npv,x,y,premium,pension,empstate))

            if np.isnan(irri) and doprint:
                print('---------\nirri {}\nnpv {}\nx {}\ny {}\nprem {}\npens {}\nemps {}\n---------\n'.format(irri,npv,x,y,premium,np.sum(pension),empstate))

            if irri<-50 and doprint:
                print('---------\nirri {}\nnpv {}\nx {}\ny {}\nprem {}\npens {}\nemps {}\n---------\n'.format(irri,npv,x,y,premium,pension,empstate))

        return irri

    def comp_irr(self):
        '''
        Laskee sisäisen tuottoasteen (IRR)
        Indeksointi puuttuu npv:n osalta
        Tuloksiin lisättävä inflaatio+palkkojen reaalikasvu = palkkojen nimellinen kasvu
        '''
        self.infostats_irr_tyel_full = np.zeros((self.n_pop,1))
        self.infostats_irr_tyel_reduced = np.zeros((self.n_pop,1))
        for k in range(self.n_pop):
            # tyel-eläke ilman vähennyksiä
            self.infostats_irr_tyel_full[k] = self.reaalinen_palkkojenkasvu*100+self.comp_annual_irr(self.infostats_npv0[k,0],self.infostats_pop_tyelpremium[:,k],self.infostats_pop_tyoelake[:,k])
            # tyel-eläke ml. muiden eläkkeiden vähenteisyys
            self.infostats_irr_tyel_reduced[k] = self.reaalinen_palkkojenkasvu*100+self.comp_annual_irr(self.infostats_npv0[k,0],self.infostats_pop_tyelpremium[:,k],self.infostats_paid_tyel_pension[:,k])

    def resident_states(self) -> list:
        '''
        Suomessa elossa olevien tilastotilat (aikuiset). v12: kaikki tilat paitsi kuollut (15) ja ulkomailla (ABROAD),
        myös äitiysvapaa (16) ja sairauspäiväraha (17) ilman työsuhdetta.
        '''
        if self.version==12:
            return [s for s in range(self.n_states) if s not in (15,self.ABROAD)]
        return [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,16]

    def children_in_finland(self,children: np.ndarray) -> np.ndarray:
        '''
        Lasten lukumäärä aika-askeleittain (summa vanhempien tiloista) ilman ulkomailla asuvien vanhempien lapsia.
        Lapset kirjataan kummallekin vanhemmalle (kerroin 0,5 summattaessa).
        '''
        cols = [s for s in range(children.shape[1]) if not (self.version==12 and s==self.ABROAD)]
        return np.sum(children[:,cols],axis=1)

    def get_alivemask(self):
        '''
        Maski (aika,henkilö): True = ei Suomessa elossa (kuollut tai v12:ssa ulkomailla, tila 18).
        '''
        mask = self.popempstate==self.env.unwrapped.get_mortstate()
        if self.version==12:
            mask = mask | (self.popempstate==self.ABROAD)
        return mask

    def get_empstatemask(self,state):
        return self.popempstate != state

    def get_gendermask(self,gender,time=True):
        if gender is None:
            gmask = np.zeros_like(self.infostats_group) # mask no-one
        else:
            if gender == 1: # naiset
                gmask = self.infostats_group<3 # maskaa miehet
            elif gender == -1: # kaikki
                gmask = self.infostats_group>9 # maskaa ei ketään
            else: # miehet
                gmask = self.infostats_group>2 # maskaa naiset

        if time:
            gendermask = np.zeros((self.n_time,self.n_pop))
            gendermask[:self.n_time,:] = gmask[:,0]
        else:
            gendermask = gmask

        return gendermask

    def get_childmask(self,childg=0,g=None):
        '''
        Maski (True = jätetään pois) lapsiryhmälle: 0 = alle 3v lapsi, 1 = nuorin 3-6v, 2 = nuorin 7-17v,
        muu = ei alle 18v lapsia. g: sukupuoli kuten get_gendermask (1 naiset, 2 miehet, -1 kaikki)
        '''
        u3 = self.infostats_pop_children_under3
        u7 = self.infostats_pop_children_under7
        u18 = self.infostats_pop_children_under18
        if childg==0: # alle 3v
            childmask = u3<1
        elif childg==1: # nuorin 3-6v: alle 7v lapsia, ei alle 3v lapsia
            childmask = (u7<1) | (u3>0)
        elif childg==2: # nuorin 7-17v: alle 18v lapsia, ei alle 7v lapsia
            childmask = (u18<1) | (u7>0)
        else: # ei lapsia
            childmask = u18>0

        if g is not None: # pois, jos lapsiryhmä TAI sukupuoli rajaa pois
            childmask = childmask | (self.get_gendermask(g,time=True)>0)

        return childmask

    def comp_aggirr(self,gender=None,full=False):
        '''
        Laskee aggregoidun sisäisen tuottoasteen (IRR)
        Indeksointi puuttuu npv:n osalta
        Tuloksiin lisättävä inflaatio+palkkojen reaalikasvu = palkkojen nimellinen kasvu
        '''
        
        if gender is None:
            alive=self.alive[-1,0]
            maxnpv = np.sum(self.infostats_npv0)/max(1,alive) # keskimääräinen npv ilman diskonttausta tarkasteluvälin lopussa

            agg_premium = np.sum(self.infostats_pop_tyelpremium,axis=1)
            agg_pensions_reduced = np.sum(self.infostats_paid_tyel_pension,axis=1)
            agg_pensions_full = np.sum(self.infostats_pop_tyoelake,axis=1)
            agg_irr_tyel_full=self.reaalinen_palkkojenkasvu*100+self.comp_annual_irr(maxnpv,agg_premium,agg_pensions_full)
            agg_irr_tyel_reduced=self.reaalinen_palkkojenkasvu*100+self.comp_annual_irr(maxnpv,agg_premium,agg_pensions_reduced)
        else:
            # valitun sukupuolen henkilöt (get_gendermask maskaa toisen sukupuolen)
            selected = (~self.get_gendermask(gender,time=False).astype(bool)[:,0]).astype(float)
            if gender==1: # naiset
                alive = np.sum(self.galive[-1,3:6])
            else: # miehet
                alive = np.sum(self.galive[-1,0:3])
        
            maxnpv = np.sum(self.infostats_npv0[:,0]*selected)/max(1,alive) # keskimääräinen npv ilman diskonttausta tarkasteluvälin lopussa

            agg_premium = np.sum(self.infostats_pop_tyelpremium*selected[None,:],axis=1)
            agg_pensions_reduced = np.sum(self.infostats_paid_tyel_pension*selected[None,:],axis=1)
            agg_pensions_full = np.sum(self.infostats_pop_tyoelake*selected[None,:],axis=1)
            agg_irr_tyel_full=self.reaalinen_palkkojenkasvu*100+self.comp_annual_irr(maxnpv,agg_premium,agg_pensions_full)
            agg_irr_tyel_reduced=self.reaalinen_palkkojenkasvu*100+self.comp_annual_irr(maxnpv,agg_premium,agg_pensions_reduced)

        if full:
            return agg_irr_tyel_full,agg_irr_tyel_reduced,agg_premium,agg_pensions_reduced,agg_pensions_full,maxnpv
        else:
            return agg_irr_tyel_full,agg_irr_tyel_reduced

    # työttömyyden kesto

    def comp_unemp_durations(self,popempstate=None,popunemprightused=None,putki=True,\
            tmtuki=False,laaja=False,outsider=False,ansiosid=True,tyott=False,kaikki=False,\
            return_q=True,max_age=100):
        '''
        Poikkileikkaushetken työttömyyskestot
        '''
        unempset=[]

        if tmtuki:
            unempset.append(13)
        if outsider:
            unempset.append(11)
        if putki:
            unempset.append(4)
        if ansiosid:
            unempset.append(0)
        if tyott:
            unempset=[0,4,13]
        if laaja:
            unempset=[0,4,11,13]
        if kaikki:
            unempset=[0,2,3,4,5,6,7,8,9,11,12,13,14,16,19]

        unempset=set(unempset)

        if popempstate is None:
            popempstate=self.popempstate

        if popunemprightused is None:
            popunemprightused=self.popunemprightused

        keskikesto = np.zeros((5,5)) # 20-29, 30-39, 40-49, 50-59, 60-69, vastaa TYJin tilastoa
        n = np.zeros(5)

        pw = self.get_pop_weights() # ryhmäpainot (aika,henkilö)
        for k in range(self.n_pop):
            for t in range(1,self.n_time):
                age=self.min_age+t*self.timestep
                if age<=max_age:
                    if popempstate[t,k] in unempset:
                        l=self.duration_agegroup(age)
                        if l is None:
                            continue

                        n[l] += pw[t,k]
                        if popunemprightused[t,k]<=0.51:
                            keskikesto[l,0] += pw[t,k]
                        elif popunemprightused[t,k]<=1.01:
                            keskikesto[l,1] += pw[t,k]
                        elif popunemprightused[t,k]<=1.51:
                            keskikesto[l,2] += pw[t,k]
                        elif popunemprightused[t,k]<=2.01:
                            keskikesto[l,3] += pw[t,k]
                        else:
                            keskikesto[l,4] += pw[t,k]

        for k in range(5):
            keskikesto[k,:] /= n[k] if n[k]>0 else 1.0

        if return_q:
            return self.empdur_to_dict(keskikesto)
        else:
            return keskikesto

    def duration_agegroup(self,age):
        '''
        Ikäryhmä 20-29, 30-39, 40-49, 50-59, 60-69 (0-4) kuten TYJ:n tilastossa; muut iät None
        '''
        if age<20 or age>=70:
            return None
        return int((age-20)//10)

    def empdur_to_dict(self,empdur):
        q={}
        q['20-29'] = empdur[0,:]
        q['30-39'] = empdur[1,:]
        q['40-49'] = empdur[2,:]
        q['50-59'] = empdur[3,:]
        q['60-65'] = empdur[4,:]
        return q

    def comp_unemp_durations_v2(self,popempstate=None,putki=True,tmtuki=False,laaja=False,\
            outsider=False,ansiosid=True,tyott=False,kaikki=False,\
            return_q=True,max_age=100):
        '''
        Poikkileikkaushetken työttömyyskestot
        Tässä lasketaan tulos tiladatasta, jolloin kyse on viimeisimmän jakson kestosta
        '''
        unempset=[]

        if tmtuki:
            unempset.append(13)
        if outsider:
            unempset.append(11)
        if putki:
            unempset.append(4)
        if ansiosid:
            unempset.append(0)
        if tyott:
            unempset=[0,4,13]
        if laaja:
            unempset=[0,4,11,13]
        if kaikki:
            unempset=[0,2,3,4,5,6,7,8,9,11,12,13,14,16,19]

        unempset=set(unempset)

        if popempstate is None:
            popempstate=self.popempstate

        keskikesto = np.zeros((5,5)) # 20-29, 30-39, 40-49, 50-59, 60-69, vastaa TYJin tilastoa
        n = np.zeros(5)

        pw = self.get_pop_weights() # ryhmäpainot (aika,henkilö)
        for k in range(self.n_pop):
            # rivi 0 (18,0 v) jää tallentamatta; aloitetaan ensimmäisestä tallennetusta rivistä
            prev_state=popempstate[1,k]
            prev_trans=1
            for t in range(1,self.n_time):
                age=self.min_age+t*self.timestep
                if age<=max_age:
                    if popempstate[t,k]!=prev_state:
                        if prev_state in unempset and popempstate[t,k] in unempset:
                            # siirtymä työttömyystilasta toiseen (esim. 0 -> 4) jatkaa samaa jaksoa
                            prev_state=popempstate[t,k]
                        elif prev_state in unempset and popempstate[t,k] not in unempset:
                            prev_state=popempstate[t,k]
                            duration=(t-prev_trans)*self.timestep
                            prev_trans=t

                            l=self.duration_agegroup(age)
                            if l is None:
                                continue

                            n[l] += pw[t,k]
                            if duration<=0.51:
                                keskikesto[l,0] += pw[t,k]
                            elif duration<=1.01:
                                keskikesto[l,1] += pw[t,k]
                            elif duration<=1.51:
                                keskikesto[l,2] += pw[t,k]
                            elif duration<=2.01:
                                keskikesto[l,3] += pw[t,k]
                            else:
                                keskikesto[l,4] += pw[t,k]
                        elif prev_state not in unempset and popempstate[t,k] in unempset:
                            prev_trans=t
                            prev_state=popempstate[t,k]
                        else: # some other state
                            prev_state=popempstate[t,k]
                            prev_trans=t

        for k in range(5):
            keskikesto[k,:] /= n[k] if n[k]>0 else 1.0

        if return_q:
            return self.empdur_to_dict(keskikesto)
        else:
            return keskikesto

    def comp_virrat(self,popempstate=None,putki=True,tmtuki=True,laaja=False,outsider=False,ansiosid=True,tyott=False,kaikki=False,max_age=100):
        tyoll_virta = np.zeros((self.n_time,1))
        tyot_virta = np.zeros((self.n_time,1))
        unempset=[]
        empset=[]

        if tmtuki:
            unempset.append(13)
        if outsider:
            unempset.append(11)
        if putki:
            unempset.append(4)
        if ansiosid:
            unempset.append(0)
        if tyott:
            unempset=[0,4,13]
        if laaja:
            unempset=[0,4,11,13]
        if kaikki:
            unempset=[0,2,3,4,5,6,7,8,9,11,12,13,14,16,19]

        empset=set([1,10])
        unempset=set(unempset)

        if popempstate is None:
            popempstate=self.popempstate

        pw = self.get_pop_weights() # ryhmäpainot (aika,henkilö)
        for k in range(self.n_pop):
            # rivi 0 (18,0 v) jää tallentamatta; aloitetaan ensimmäisestä tallennetusta rivistä
            prev_state=popempstate[1,k]
            prev_trans=1
            for t in range(1,self.n_time):
                age=self.min_age+t*self.timestep
                if age<=max_age:
                    if popempstate[t,k]!=prev_state:
                        if prev_state in unempset and popempstate[t,k] in empset:
                            tyoll_virta[t] += pw[t,k]
                            prev_state=popempstate[t,k]
                        elif prev_state in empset and popempstate[t,k] in unempset:
                            tyot_virta[t] += pw[t,k]
                            prev_state=popempstate[t,k]
                        else: # some other state
                            prev_state=popempstate[t,k]

        return tyoll_virta,tyot_virta

    def comp_tyollistymisdistribs(self,popempstate=None,popunemprightleft=None,putki=True,tmtuki=True,laaja=False,outsider=False,ansiosid=True,tyott=False,max_age=100):
        '''
        Laskee työllistyneiden osuuden eri aikoina
        '''
        tyoll_distrib=Jakauma()
        tyoll_distrib_bu=Jakauma()
        unempset=[]

        if tmtuki:
            unempset.append(13)
        if outsider:
            unempset.append(11)
        if putki:
            unempset.append(4)
        if ansiosid:
            unempset.append(0)
        if tyott:
            unempset=[0,4,13]

        if laaja:
            unempset=[0,4,11,13]

        empset=set([1,10])
        unempset=set(unempset)

        if popempstate is None or popunemprightleft is None:
            popempstate=self.popempstate
            popunemprightleft=self.popunemprightleft

        pw = self.get_pop_weights() # ryhmäpainot (aika,henkilö)
        for k in range(self.n_pop):
            # rivi 0 (18,0 v) jää tallentamatta ja on nolla; aloitetaan ensimmäisestä tallennetusta rivistä
            prev_state=popempstate[1,k]
            prev_trans=1
            for t in range(2,self.n_time):
                age=self.min_age+t*self.timestep
                if age<=max_age:
                    if popempstate[t,k]!=prev_state:
                        if prev_state in unempset and popempstate[t,k] in empset:
                            tyoll_distrib.lisaa((t-prev_trans)*self.timestep,pw[t,k])
                            tyoll_distrib_bu.lisaa(popunemprightleft[t,k],pw[t,k])
                            prev_state=popempstate[t,k]
                            prev_trans=t
                        elif prev_state in unempset and popempstate[t,k] in unempset: # sama työttömyysjakso jatkuu
                            prev_state=popempstate[t,k]
                        else: # some other state
                            prev_state=popempstate[t,k]
                            prev_trans=t

        return tyoll_distrib,tyoll_distrib_bu
    
    def comp_tyollistymisdistribs_v2(self,popempstate=None,popunemprightleft=None,putki=True,tmtuki=True,laaja=False,outsider=False,ansiosid=True,tyott=False,max_age=100):
        '''
        Laskee työllistyneiden osuuden eri aikoina
        '''
        tyoll_distrib=Jakauma()
        tyoll_distrib_bu=Jakauma()
        unempset=[]

        if tmtuki:
            unempset.append(13)
        if outsider:
            unempset.append(11)
        if putki:
            unempset.append(4)
        if ansiosid:
            unempset.append(0)
        if tyott:
            unempset=[0,4,13]

        if laaja:
            unempset=[0,4,11,13]

        empset=set([1,10])
        unempset=set(unempset)

        if popempstate is None or popunemprightleft is None:
            popempstate=self.popempstate
            popunemprightleft=self.popunemprightleft

        pw = self.get_pop_weights() # ryhmäpainot (aika,henkilö)
        for k in range(self.n_pop):
            # rivi 0 (18,0 v) jää tallentamatta; aloitetaan ensimmäisestä tallennetusta rivistä
            prev_state=popempstate[1,k]
            prev_trans=1
            passed = False
            for t in range(1,self.n_time):
                age=self.min_age+t*self.timestep
                if age<=max_age:
                    if popempstate[t,k]!=prev_state:
                        if prev_state in unempset and popempstate[t,k] in empset:
                            tyoll_distrib.lisaa((t-prev_trans)*self.timestep,pw[t,k])
                            tyoll_distrib_bu.lisaa(popunemprightleft[t,k],pw[t,k])
                            prev_state=popempstate[t,k]
                            prev_trans=t
                        else: # some other state
                            prev_state=popempstate[t,k]
                            prev_trans=t

                        if popempstate[t,k] in empset:
                            passed = True
                        else:
                            passed = False

        return tyoll_distrib,tyoll_distrib_bu

    def comp_unempbasis_distribs(self,popempstate=None,popunemprightleft=None,ansiosid=True,putki=True,tyott=True,max_age=70):
        '''
        computes the disribution of employment and unemployment spells
        '''
        unemp_distrib=Jakauma()
        unempset=[]

        if putki:
            unempset.append(4)
        if ansiosid:
            unempset.append(0)
        if tyott:
            unempset=[0,4]

        if popempstate is None or popunemprightleft is None:
            popempstate=self.popempstate
            popunemprightleft=self.popunemprightleft

        unempset=set(unempset)

        pw = self.get_pop_weights() # ryhmäpainot (aika,henkilö)
        for k in range(self.n_pop):
            # rivi 0 (18,0 v) jää tallentamatta; aloitetaan ensimmäisestä tallennetusta rivistä
            prev_state=popempstate[1,k]
            prev_trans=1
            for t in range(1,self.n_time):
                age=self.min_age+t*self.timestep
                if age<=max_age:
                    if popempstate[t,k]!=prev_state:
                        if prev_state not in unempset and popempstate[t,k] in unempset:
                            unemp_distrib.lisaa(self.infostats_unempwagebasis_acc[t,k],pw[t,k])
                    prev_state=popempstate[t,k]

        return unemp_distrib

    def comp_empdistribs(self,popempstate=None,popunemprightleft=None,putki=True,tmtuki=True,laaja=False,outsider=False,ansiosid=True,tyott=False,max_age=100):
        '''
        computes the disribution of employment and unemployment spells
        '''
        unemp_distrib=Jakauma()
        unemp_distrib_bu=Jakauma()
        emp_distrib=Jakauma()
        unempset=[]

        if tmtuki:
            unempset.append(13)
        if outsider:
            unempset.append(11)
        if putki:
            unempset.append(4)
        if ansiosid:
            unempset.append(0)
        if tyott:
            unempset=[0,4,13]

        if laaja:
            unempset=[0,4,11,13]

        if popempstate is None or popunemprightleft is None:
            popempstate=self.popempstate
            popunemprightleft=self.popunemprightleft

        empset=set([1,10])
        unempset=set(unempset)

        pw = self.get_pop_weights() # ryhmäpainot (aika,henkilö)
        for k in range(self.n_pop):
            # rivi 0 (18,0 v) jää tallentamatta ja on nolla; aloitetaan ensimmäisestä tallennetusta rivistä
            prev_state=popempstate[1,k]
            prev_trans=1
            for t in range(2,self.n_time):
                age=self.min_age+t*self.timestep
                if age<=max_age:
                    if popempstate[t,k]!=prev_state:
                        if prev_state in unempset and popempstate[t,k] not in unempset:
                            unemp_distrib.lisaa((t-prev_trans)*self.timestep,pw[t,k])
                            unemp_distrib_bu.lisaa(popunemprightleft[t,k],pw[t,k])

                            prev_state=popempstate[t,k]
                            prev_trans=t
                        elif prev_state in unempset and popempstate[t,k] in unempset: # sama työttömyysjakso jatkuu
                            prev_state=popempstate[t,k]
                        elif prev_state in empset and popempstate[t,k] not in unempset:
                            emp_distrib.lisaa((t-prev_trans)*self.timestep,pw[t,k])
                            prev_state=popempstate[t,k]
                            prev_trans=t
                        else: # some other state
                            prev_state=popempstate[t,k]
                            prev_trans=t

        return unemp_distrib,emp_distrib,unemp_distrib_bu

    def comp_tmtuki_kestot(self,rajat=(2,5,10),min_obs=30):
        '''
        Osuus työmarkkinatuella (tila 13) olevista, joiden yhtäjaksoinen työttömyys on kestänyt yli rajat vuotta, ikävuosittain.

        Kestoon lasketaan ansiosidonnainen, lisäpäivät ja työmarkkinatuki (tilat 0, 4 ja 13). Sairauspäiväraha ilman
        työsuhdetta (tila 17) ei katkaise jaksoa mutta ei myöskään kerrytä kestoa. Muu tila nollaa keston.
        Henkilöt painotetaan iän ja ryhmän mukaan. Ikävuosi on nan, jos siinä (erittelyssä: ryhmässä) on alle min_obs havaintoa.
        Osuudet eritellään myös sen mukaan, alkoiko jakso ansiosidonnaiselta (tilat 0 ja 4) vai työmarkkinatuelta (13).
        Erittelyssä jakaja on kunkin ryhmän oma koko eli työmarkkinatuella olevat, joiden jakso alkoi samalta etuudelta.
        Palauttaa (ikävuodet, osuudet[ikä,raja], osuudet_alku[ikä,raja,alku]), alku 0 = ansiosidonnainen, 1 = työmarkkinatuki.
        '''
        pop = np.asarray(self.popempstate)
        n_time = min(pop.shape[0],self.n_time)
        paino = np.asarray(self.get_scalex())[:n_time,:1]*self.get_pop_weights(np.arange(n_time))
        ika = np.floor(self.min_age+np.arange(n_time)*self.timestep+1e-6).astype(int)
        iat = np.arange(ika[0],ika[-1]+1)
        yli = np.zeros((len(iat),len(rajat),2))
        kaikki = np.zeros((len(iat),2)) # työmarkkinatuella olevat alkuetuuden mukaan
        n_obs = np.zeros((len(iat),2))
        kesto = np.zeros(pop.shape[1],dtype=int) # askelia työttömänä nykyisessä jaksossa
        alku_tmt = np.zeros(pop.shape[1],dtype=bool) # alkoiko nykyinen jakso työmarkkinatuelta
        # rivi 0 (18,0 v) jää tallentamatta ja on nolla; aloitetaan ensimmäisestä tallennetusta rivistä
        for t in range(1,n_time):
            tila = pop[t]
            tyoton = np.isin(tila,(0,4,13))
            tauko = (tila==self.sickleave_nonwork_state) if self.sickleave_nonwork_state is not None else np.zeros_like(tyoton)
            tm = tila==13
            alku_tmt = np.where(tyoton & (kesto==0),tm,alku_tmt)
            kesto = np.where(tyoton,kesto+1,np.where(tauko,kesto,0))
            k = ika[t]-iat[0]
            for a,ryhma in enumerate((tm & ~alku_tmt,tm & alku_tmt)):
                kaikki[k,a] += paino[t,ryhma].sum()
                n_obs[k,a] += ryhma.sum()
            for j,raja in enumerate(rajat):
                pitka = tm & (kesto*self.timestep>raja+1e-6)
                yli[k,j,0] += paino[t,pitka & ~alku_tmt].sum()
                yli[k,j,1] += paino[t,pitka & alku_tmt].sum()

        def osuus(osa,koko,n):
            ok = (n>=min_obs) & (koko>0)
            return np.where(ok[:,None],osa/np.where(ok,koko,1.0)[:,None],np.nan)

        osuudet = osuus(yli.sum(axis=2),kaikki.sum(axis=1),n_obs.sum(axis=1))
        osuudet_alku = np.stack([osuus(yli[:,:,a],kaikki[:,a],n_obs[:,a]) for a in (0,1)],axis=2)

        return iat,osuudet,osuudet_alku

    def comp_empdistribs_v2(self,popempstate=None,popunemprightleft=None,putki=True,tmtuki=True,laaja=False,outsider=False,ansiosid=True,tyott=False,max_age=100,filter=400):
        '''
        Työttömien siirtyminen pois työttömyydestä ensimmäistä kertaa
        jakauma

        mikä ero?
        '''
        unemp_distrib=Jakauma()
        unemp_distrib_bu=Jakauma()
        emp_distrib=Jakauma()
        unempset=[]

        if tmtuki:
            unempset.append(13)
        if outsider:
            unempset.append(11)
        if putki:
            unempset.append(4)
        if ansiosid:
            unempset.append(0)
        if tyott:
            unempset=[0,4,13]

        if laaja:
            unempset=[0,4,11,13]

        unempset_large = set([0,4,13])

        if popempstate is None or popunemprightleft is None:
            popempstate=self.popempstate
            popunemprightleft=self.popunemprightleft

        empset=set([1,10])
        empset_large=set([1,5,6,10])
        unempset=set(unempset)

        full_set = set(range(self.n_states)) # kaikki tilastotilat, myös kuollut (15), 17 ja ulkomailla (18)
        not_unempset_large = full_set - unempset_large
        not_unempset = full_set - unempset

        pw = self.get_pop_weights() # ryhmäpainot (aika,henkilö)
        for k in range(self.n_pop):
            # rivi 0 (18,0 v) jää tallentamatta; aloitetaan ensimmäisestä tallennetusta rivistä
            prev_state = popempstate[1,k]
            prev_trans = 1
            start_unemp = False
            for t in range(1,self.n_time):
                age = self.min_age+t*self.timestep
                if age <= max_age:                    
                    if popempstate[t,k] != prev_state:
                        if prev_state in unempset and popempstate[t,k] in not_unempset_large:
                            unemp_distrib.lisaa((t-prev_trans)*self.timestep,pw[t,k])
                            unemp_distrib_bu.lisaa(popunemprightleft[t,k],pw[t,k])
                            prev_state = popempstate[t,k]
                            prev_trans = t
                            start_unemp = False
                        elif prev_state in unempset and popempstate[t,k] in unempset_large:
                            start_unemp = True
                        elif start_unemp and prev_state in unempset_large and popempstate[t,k] in not_unempset and popempstate[t,k] in unempset_large:
                            unemp_distrib.lisaa((t-prev_trans)*self.timestep,pw[t,k])
                            unemp_distrib_bu.lisaa(popunemprightleft[t,k],pw[t,k])
                            prev_state = popempstate[t,k]
                            prev_trans = t
                            start_unemp = False
                        elif prev_state in empset and popempstate[t,k] in not_unempset_large:
                            emp_distrib.lisaa((t-prev_trans)*self.timestep,pw[t,k])
                            prev_state = popempstate[t,k]
                            prev_trans = t
                            start_unemp = False
                        else: # some other state
                            prev_state = popempstate[t,k]
                            prev_trans = t
                            start_unemp = False

        return unemp_distrib,emp_distrib,unemp_distrib_bu        

    def empdist_stat(self):
        ratio = np.array([1,0.287024901703801,0.115508955875928,0.0681083442551332,0.0339886413280909,0.0339886413280909,0.0114460463084316,0.0114460463084316,0.0114460463084316,0.00419397116644823,0.00419397116644823,0.00419397116644823,0.00419397116644823,0.00419397116644823,0.00419397116644823,0.00419397116644823,0.00419397116644823,0.00166011358671909,0.00166011358671909,0.00166011358671909,0.00166011358671909,0.00166011358671909,0.00166011358671909,0.00166011358671909,0.00166011358671909,0.00104849279161206,0.00104849279161206,0.00104849279161206,0.00104849279161206,0.00104849279161206,0.00104849279161206,0.00104849279161206,0.00104849279161206])

        return ratio

    def comp_empratios_gender(self,gempstate=None,galive=None,unempratio=True,gender='men'):
        if gempstate is None:
            gempstate = self.gempstate
        if galive is None:
            galive = self.galive
        if gender=='men': # men
            gempstate2 = np.sum(gempstate[:,:,0:3],axis=2)
            alive = np.zeros((galive.shape[0],1))
            alive[:,0] = np.sum(galive[:,0:3],1)
        else: # women
            gempstate2 = np.sum(gempstate[:,:,3:6],axis=2)
            alive = np.zeros((galive.shape[0],1))
            alive[:,0] = np.sum(galive[:,3:6],1)

        tyollisyysaste,osatyoaste,tyottomyysaste,ka_tyottomyysaste = \
            self.comp_empratios(gempstate2,alive,unempratio=unempratio)

        return tyollisyysaste,osatyoaste,tyottomyysaste,ka_tyottomyysaste

    def comp_empratios_groups(self,unempratio=True,g=None):
        if g is None:
            x = self.galive.shape[0]
            tyollisyysaste = np.zeros((x,6))
            osatyoaste = np.zeros((x,6))
            tyottomyysaste = np.zeros((x,6))
            ka_tyottomyysaste = np.zeros(6)

            for g in range(6):
                gempstate = self.gempstate[:,:,g]#,axis=2)
                alive = self.galive[:,g][:,None] # np.sum(self.galive[:,g],1)

                ta,ota,tta,ka_tta = \
                    self.comp_empratios(gempstate,alive,unempratio=unempratio)
                tyollisyysaste[:,g]=ta
                osatyoaste[:,g]=ota
                tyottomyysaste[:,g]=tta
                ka_tyottomyysaste[g]=ka_tta
        else:
            gempstate = self.gempstate[:,:,g]#,axis=2)
            alive = self.galive[:,g][:,None] # np.sum(self.galive[:,g],1)

            #print('comp_empratios_groups',gempstate.shape,alive.shape)

            tyollisyysaste,osatyoaste,tyottomyysaste,ka_tyottomyysaste = \
                self.comp_empratios(gempstate,alive,unempratio=unempratio)

        return tyollisyysaste,osatyoaste,tyottomyysaste,ka_tyottomyysaste        

    def comp_workforce_group(self,emp=None,by_age=True,ratio=False):
        if self.version in self.complexmodels:
            if emp is None:
                employed=self.gempstate[:,1,:]
                retired=self.gempstate[:,2,:]
                unemployed=self.gempstate[:,0,:]
                disabled=self.gempstate[:,1,:]
                piped=self.gempstate[:,4,:]
                mother=self.gempstate[:,5,:]
                dad=self.gempstate[:,6,:]
                kotihoidontuki=self.gempstate[:,7,:]
                vetyo=self.gempstate[:,9,:]
                veosatyo=self.gempstate[:,8,:]
                osatyo=self.gempstate[:,10,:]
                outsider=self.gempstate[:,11,:]
                student=np.sum(self.gempstate[:,self.student_states,:],axis=1)
                tyomarkkinatuki=self.gempstate[:,13,:]
                sv=self.gempstate[:,14,:]
            else:
                employed=emp[:,1,:]
                retired=emp[:,2,:]
                unemployed=emp[:,0,:]
                disabled=emp[:,1,:]
                piped=emp[:,4,:]
                mother=emp[:,5,:]
                dad=emp[:,6,:]
                kotihoidontuki=emp[:,7,:]
                vetyo=emp[:,9,:]
                veosatyo=emp[:,8,:]
                osatyo=emp[:,10,:]
                outsider=emp[:,11,:]
                student=np.sum(emp[:,self.student_states,:],axis=1)
                tyomarkkinatuki=emp[:,13,:]
                sv=emp[:,14,:]
            if ratio:
                workforce=(employed+osatyo+veosatyo+vetyo+unemployed+piped+tyomarkkinatuki+dad+mother+sv)/self.galive[:,:]
            else:
                workforce=(employed+osatyo+veosatyo+vetyo+unemployed+piped+tyomarkkinatuki+dad+mother+sv)
        elif self.version in set([0,101]):
            if False:
                osatyo=emp[:,3]
            else:
                osatyo=0
            employed=self.gempstate[:,1,:]
            unemployed=emp[:,0,:]
            if ratio:
                workforce=(employed+osatyo+unemployed)/alive[:,0]
            else:
                workforce=(employed+osatyo+unemployed)

        if not by_age:
            workforce=np.sum(workforce,1)

        return workforce        

    def comp_workforce(self,emp=None,alive=None,by_age=True,ratio=False):
        if emp is None:
            emp=self.empstate
        if alive is None:
            alive=self.alive

        employed=emp[:,1]
        retired=emp[:,2]
        unemployed=emp[:,0]

        if self.version in self.complexmodels:
            disabled=emp[:,3]
            piped=emp[:,4]
            mother=emp[:,5]
            dad=emp[:,6]
            kotihoidontuki=emp[:,7]
            vetyo=emp[:,9]
            veosatyo=emp[:,8]
            osatyo=emp[:,10]
            outsider=emp[:,11]
            student=np.sum(emp[:,self.student_states],axis=1)
            tyomarkkinatuki=emp[:,13]
            sv=emp[:,14]
            if ratio:
                workforce=(employed+osatyo+veosatyo+vetyo+unemployed+piped+tyomarkkinatuki+mother+dad+sv)/alive[:,0]
            else:
                workforce=(employed+osatyo+veosatyo+vetyo+unemployed+piped+tyomarkkinatuki+mother+dad+sv)
        elif self.version in set([0,101]):
            if False:
                osatyo=emp[:,3]
            else:
                osatyo=0

            if ratio:
                workforce=(employed+osatyo+unemployed)/alive[:,0]
            else:
                workforce=(employed+osatyo+unemployed)

        if not by_age:
            workforce=np.sum(workforce,1)

        return workforce[:,None]

    def comp_empratios(self,emp,alive,unempratio=True):

        employed=emp[:,1]
        retired=emp[:,2]
        unemployed=emp[:,0]

        if self.version in self.recentmodels:
            disabled=emp[:,3]
            piped=emp[:,4]
            mother=emp[:,5]
            dad=emp[:,6]
            kotihoidontuki=emp[:,7]
            vetyo=emp[:,9]
            veosatyo=emp[:,8]
            osatyo=emp[:,10]
            outsider=emp[:,11]
            student=np.sum(emp[:,self.student_states],axis=1) # isyysvapaa (6) ei ole opiskelija
            tyomarkkinatuki=emp[:,13]
            sv=emp[:,14]
            tyollisyysaste=100*(employed+osatyo+veosatyo+vetyo+dad+mother+sv)/alive[:,0]
            if False:
                student_at_work=emp[:,16]
                osatyoaste=100*(osatyo+veosatyo+student_at_work)/(employed+osatyo+veosatyo+vetyo+student_at_work)
            else:
                osatyoaste=100*(osatyo+veosatyo)/(employed+osatyo+veosatyo+vetyo)

            if unempratio:
                workforce = self.comp_workforce(emp,alive)
                tyottomyysaste=100*(unemployed+piped+tyomarkkinatuki)/workforce[:,0]
                ka_tyottomyysaste=100*np.sum(unemployed+tyomarkkinatuki+piped)/np.sum(workforce)
            else:
                tyottomyysaste=100*(unemployed+piped+tyomarkkinatuki)/alive[:,0]
                ka_tyottomyysaste=100*np.sum(unemployed+tyomarkkinatuki+piped)/np.sum(alive[:,0])
        elif self.version in set([0,101]):
            if False:
                osatyo=emp[:,3]
            else:
                osatyo=0
            tyollisyysaste=100*(employed+osatyo)/alive[:,0]
            #osatyoaste = np.zeros(employed.shape)
            osatyoaste=100*(osatyo)/(employed+osatyo)
            if unempratio:
                tyottomyysaste=100*(unemployed)/(unemployed+employed+osatyo)
                ka_tyottomyysaste=100*np.sum(unemployed)/np.sum(unemployed+employed+osatyo)
            else:
                tyottomyysaste=100*(unemployed)/alive[:,0]
                ka_tyottomyysaste=100*np.sum(unemployed)/np.sum(alive[:,0])

        return tyollisyysaste,osatyoaste,tyottomyysaste,ka_tyottomyysaste

    def comp_decisionratios(self,emp,alive):
        '''
        Päätöspohjaisesti valitut tilat
        '''
        employed=emp[:,1]
        retired=emp[:,2]
        unemployed=emp[:,0]

        disabled=emp[:,3]
        piped=emp[:,4]
        mother=emp[:,5]
        dad=emp[:,6]
        kotihoidontuki=emp[:,7]
        vetyo=emp[:,9]
        veosatyo=emp[:,8]
        osatyo=emp[:,10]
        outsider=emp[:,11]
        student=np.sum(emp[:,self.student_states],axis=1)
        tyomarkkinatuki=emp[:,13]
        sv=emp[:,14]
        tyolliset=(employed+osatyo+veosatyo+vetyo+dad+mother+sv)/alive[:,0]
        tyottomat=(unemployed+piped+tyomarkkinatuki)/alive[:,0]
        vella=(retired+disabled)/alive[:,0]
        yhteensa=vella+tyolliset+tyottomat
        tyolliset_osuus=tyolliset/yhteensa
        tyottomat_osuus=tyottomat/yhteensa
        vella_osuus=vella/yhteensa

        return tyolliset_osuus,tyottomat_osuus,vella_osuus
        
    def comp_ptproportions(self):
        ptsuhde = np.empty((self.n_groups,self.n_time,3))
        ftsuhde = np.empty((self.n_groups,self.n_time,3))
        combisuhde = np.empty((self.n_groups,self.n_time,6))
        veptsuhde = np.empty((self.n_groups,self.n_time,3))
        veftsuhde = np.empty((self.n_time,self.n_time,3))
        agg_ptsuhde = np.empty((3,3))
        agg_ftsuhde = np.empty((3,3))
        agg_combisuhde = np.empty((3,6))

        a1 = 0 # self.map_age(minage)
        e1 = self.n_time # self.map_age(maxage)

        for g in range(3):
            if g==0:
                gset=[0,1,2,3,4,5]
            elif g==1:
                gset=[0,1,2]
            else:
                gset=[3,4,5]
            agg_ptsuhde[g,:] = np.sum(self.infostats_pt_act[:,10,gset,:],axis=(0,1)) / np.sum(self.infostats_pt_act[:,10,gset,:],axis=(0,1,2))
            agg_ftsuhde[g,:] = np.sum(self.infostats_pt_act[:,1,gset,:],axis=(0,1)) / np.sum(self.infostats_pt_act[:,1,gset,:],axis=(0,1,2))

            s_pt = np.sum(self.infostats_pt_act[a1:e1,10,gset,:],axis=1)
            s_ft = np.sum(self.infostats_pt_act[a1:e1,1,gset,:],axis=1)
            s_ptft = (np.sum(self.infostats_pt_act[a1:e1,1,gset,:],axis=(0,1,2))+np.sum(self.infostats_pt_act[a1:e1,10,gset,:],axis=(0,1,2)))
            agg_combisuhde[g,0:3] = np.sum(s_pt,axis=0) / s_ptft
            agg_combisuhde[g,3:6] = np.sum(s_ft,axis=0) / s_ptft
            ptsuhde[g,a1:e1,:] = s_pt / np.sum(self.infostats_pt_act[a1:e1,10,gset,:],axis=(1,2))[:,None]
            ftsuhde[g,a1:e1,:] = s_ft / np.sum(self.infostats_pt_act[a1:e1,1,gset,:],axis=(1,2))[:,None]
            combisuhde[g,a1:e1,0:3] = s_pt/np.sum(s_pt+s_ft)
            combisuhde[g,a1:e1,3:6] = s_ft/np.sum(s_pt+s_ft)
            veptsuhde[g,a1:e1,:] = np.sum(self.infostats_pt_act[a1:e1,8,gset,:],axis=1) / np.sum(self.infostats_pt_act[a1:e1,8,gset,:],axis=(1,2))[:,None]
            veftsuhde[g,a1:e1,:] = np.sum(self.infostats_pt_act[a1:e1,9,gset,:],axis=1) / np.sum(self.infostats_pt_act[a1:e1,9,gset,:],axis=(1,2))[:,None]

        return agg_ptsuhde,agg_ftsuhde,ptsuhde,ftsuhde,veptsuhde,veftsuhde,combisuhde,agg_combisuhde
        
    def comp_taxratios(self,grouped=False):
        valtionvero_osuus=100*np.sum(self.infostats_valtionvero_distrib,0)/np.sum(self.infostats_valtionvero_distrib)
        kunnallisvero_osuus=100*np.sum(self.infostats_kunnallisvero_distrib,0)/np.sum(self.infostats_kunnallisvero_distrib)
        vero_osuus=100*(np.sum(self.infostats_kunnallisvero_distrib,0)+np.sum(self.infostats_valtionvero_distrib,0))/(np.sum(self.infostats_kunnallisvero_distrib)+np.sum(self.infostats_valtionvero_distrib))

        if grouped:
            vv_osuus=self.group_taxes(valtionvero_osuus)
            kv_osuus=self.group_taxes(kunnallisvero_osuus)
            v_osuus=self.group_taxes(vero_osuus)
        else:
            vv_osuus=valtionvero_osuus
            kv_osuus=kunnallisvero_osuus
            v_osuus=vero_osuus

        return vv_osuus,kv_osuus,v_osuus

    def group_taxes(self,ratios):
        '''
        Tilakohtaiset luvut ryhmiin: 0 etuudella olevat, 1 työssä, 2 eläkkeellä, 3 työssä ja ve+työ.
        Tila 16 on v7-v11:ssä työssä oleva opiskelija (työssä), v12:ssa äitiysvapaa ilman työsuhdetta (etuudella).
        '''
        ratios = np.asarray(ratios)
        n = ratios.shape[-1]
        def summa(tilat):
            return np.sum(ratios[...,[k for k in tilat if k < n]],axis = -1)
        tyossa = [1,10]+([self.working_student_state] if self.working_student_state is not None else [])
        etuudella = [0,4,5,6,7,11,12,13,14,17,19]+([16] if self.working_student_state is None else [])
        if ratios.ndim>1:
            vv_osuus = np.zeros((ratios.shape[0],5))
            vv_osuus[:,0] = summa(etuudella)
            vv_osuus[:,1] = summa(tyossa)
            vv_osuus[:,2] = summa([2,3,8,9])
            vv_osuus[:,3] = summa(tyossa+[8,9])
        else:
            vv_osuus = np.zeros((4))
            vv_osuus[0] = summa(etuudella)
            vv_osuus[1] = summa(tyossa)
            vv_osuus[2] = summa([2,3,8,9])
            vv_osuus[3] = summa(tyossa+[8,9])
        return vv_osuus

    def emtr_states(self,laaja: bool=True) -> list:
        '''
        Tilat, joille efektiiviset rajaveroasteet lasketaan: kaikki Suomessa asuvien tilat paitsi eläkkeet (2, 3) ja kuollut.
        laaja=False: vain työ-, työttömyys-, kotihoidontuki- ja sairauspäivärahatilat (ei vanhempainvapaita, opiskelijoita
        eikä työvoiman ulkopuolisia).
        '''
        if laaja:
            tilat = [0,1,4,5,6,7,8,9,10,11,12,13,14,16,17,19]
        else:
            tilat = [0,1,4,7,8,9,10,13,14,17]
        return [k for k in tilat if k < self.n_states]

    def comp_verokiila(self,include_retwork=True,debug=False):
        '''
        Computes the tax effect as in Lundberg 2017
        However, this applies the formulas for averages
        '''
        if debug:
            print('comp_verokiila')
        demog2=self.empstats.get_demog()
        scalex=demog2/self.alive

        valtionvero_osuus = np.sum(self.infostats_valtionvero_distrib*scalex,0)
        kunnallisvero_osuus = np.sum(self.infostats_kunnallisvero_distrib*scalex,0)
        taxes_distrib = np.sum(self.infostats_taxes_distrib*scalex,0)
        taxes=self.group_taxes(taxes_distrib)

        q=self.comp_budget()
        q2=self.comp_participants(scale=True,include_retwork=include_retwork)
        #htv=q2['palkansaajia']
        #muut_tulot=q['muut tulot']

        # kulutuksen verotus
        tyotulosumma=q[self.labels['tyotulosumma']]
        ta_maksut=q[self.labels['ta_maksut']]
        tC=0.24*max(0,tyotulosumma-taxes[3])
        # (työssäolevien verot + ta-maksut + kulutusvero)/(työtulosumma + ta-maksut)
        kiila=(taxes[3]+ta_maksut+tC)/(tyotulosumma+ta_maksut)
        qq={}
        qq['tI'] = taxes[3]/tyotulosumma
        qq['tC'] = tC/tyotulosumma
        qq['tP'] = ta_maksut/tyotulosumma

        if debug:
            print('qq',qq,'kiila',kiila)

        return kiila,qq

    def comp_verokiila_kaikki_ansiot(self):
        demog2=self.empstats.get_demog()
        scalex=demog2/self.alive

        valtionvero_osuus = np.sum(self.infostats_valtionvero_distrib*scalex,0)
        kunnallisvero_osuus = np.sum(self.infostats_kunnallisvero_distrib*scalex,0)
        taxes_distrib = np.sum(self.infostats_taxes_distrib*scalex,0)
        taxes=self.group_taxes(taxes_distrib)

        q=self.comp_budget()
        q2=self.comp_participants(scale=True)
        # kulutuksen verotus
        tyotulosumma=q[self.labels['tyotulosumma']]
        ta_maksut=q[self.labels['ta_maksut']]
        tC=0.2*max(0,tyotulosumma-taxes[3])
        # (työssäolevien verot + ta-maksut + kulutusvero)/(työtulosumma + ta-maksut)
        kiila=(taxes[0]+ta_maksut+tC)/(tyotulosumma+q[self.labels['verotettava etuusmeno']]+ta_maksut)
        qq={}
        qq['tI'] = taxes[0]/tyotulosumma
        qq['tC'] = tC/tyotulosumma
        qq['tP'] = ta_maksut/tyotulosumma

        return kiila,qq

    def v2_states(self,x):
        return 'Ansiosidonnaisella {:.2f}\nKokoaikatyössä {:.2f}\nVanhuuseläkeläiset {:.2f}\nTyökyvyttömyyseläkeläiset {:.2f}\n'.format(x[0],x[1],x[2],x[3])+\
          'Putkessa {:.2f}\nÄitiysvapaalla {:.2f}\nIsyysvapaalla {:.2f}\nKotihoidontuella {:.2f}\n'.format(x[4],x[5],x[6],x[7])+\
          'VE+OA {:.2f}\nVE+kokoaika {:.2f}\nOsa-aikatyö {:.2f}\nTyövoiman ulkopuolella {:.2f}\n'.format(x[8],x[9],x[10],x[11])+\
          'Opiskelija/Armeija {:.2f}\nTM-tuki {:.2f}\n'.format(x[12],x[13])

    def v2_groupstates(self,xx):
        x=self.group_taxes(xx)
        return 'Etuudella olevat {:.2f}\nTyössä {:.2f}\nEläkkeellä {:.2f}\n'.format(x[0],x[1],x[2])

    def count_putki(self,emps=None):
        if emps is None:
            piped = np.reshape(self.empstate[:,4],(self.empstate[:,4].shape[0],1))
            demog2=self.empstats.get_demog()
            putkessa=self.timestep*np.nansum(piped[1:]/self.alive[1:]*demog2[1:])
            return putkessa
        else:
            piped = np.reshape(emps[:,4],(emps[:,4].shape[0],1))
            demog2=self.empstats.get_demog()
            alive = np.sum(emps,axis=1,keepdims=True)
            putkessa=self.timestep*np.nansum(piped[1:]/alive[1:]*demog2[1:])
            return putkessa

    def vector_to_array(self,x):
        return x[:,None]

    def comp_scaled_consumption(self,x0,averaged=False,t0=1,debug=False):
        '''
        Computes discounted actual reward at each time point
        with a given scaling x

        averaged determines whether the value is averaged over time or not
        '''
        x=x0[0]
        u = np.zeros((self.n_time,1))
        for k in range(self.n_pop):
            #g=self.infostats_group[k]
            for t in range(1,self.n_time-1):
                age=t*self.timestep+self.min_age
                income=self.infostats_poptulot_netto[t,k]
                employment_state=self.popempstate[t,k]
                v,_=self.env.unwrapped.log_utility((1+x)*income,employment_state,age)
                if not np.isfinite(v):
                    if debug:
                        print('NaN',v,income,employment_state,age)
                    v=0
                u[t] += v

            t=self.n_time-1
            age=t*self.timestep+self.min_age
            income=self.infostats_poptulot_netto[t,k]
            employment_state=self.popempstate[t,k]
            v0,_=self.env.unwrapped.log_utility(income,employment_state,age)
            if not np.isfinite(v0):
                factor=0
            else:
                factor=self.poprewstate[t,k]/v0 # life expectancy
            v,_=self.env.unwrapped.log_utility((1+x)*income,employment_state,age)
            if np.isnan(v) and debug:
                print('NaN',v,income,employment_state,age)
            if np.isnan(factor) and debug:
                print('NaN',factor,v0)

            u[t] += v*factor
            if np.isnan(u[t]) and debug:
                print('NaN',age,v,v*factor,factor,u[t],income,employment_state)

        u=u/self.n_pop
        w = np.zeros((self.n_time,1))
        w[-1] = u[-1]
        for t in range(self.n_time-2,0,-1):
            w[t] = u[t]+self.gamma*w[t+1]

        if averaged:
            ret = np.mean(w[t0:])
        else:
            ret=w[t0]

        if not np.isfinite(ret):
            if debug:
                print('u',u,'\nw',w)
            u = np.zeros((self.n_time,1))
            for k in range(self.n_pop):
                #g=self.infostats_group[k]
                for t in range(1,self.n_time-1):
                    age=t+self.min_age
                    income=self.infostats_poptulot_netto[t,k]
                    employment_state=self.popempstate[t,k]
                    v,_=self.env.unwrapped.log_utility((1+x)*income,employment_state,age,debug=False) #,g=g,pinkslip=pinkslip)
                    if not np.isfinite(v):
                        v=0
                    u[t] += v
                t=self.n_time-1
                age=t-1+self.min_age
                income=self.infostats_poptulot_netto[t,k]
                employment_state=self.popempstate[t,k]
                v0,_=self.env.unwrapped.log_utility(income,employment_state,age,debug=False) #,g=g,pinkslip=pinkslip)
                if not np.isfinite(v0):
                    v0=0
                    factor=0
                else:
                    factor=self.poprewstate[t,k]/v0 # life expectancy
                v,_=self.env.unwrapped.log_utility((1+x)*income,employment_state,age,debug=False) #,g=g,pinkslip=pinkslip)
                if not np.isfinite(v):
                    v=0
                u[t] += v*factor

        return ret

    def comp_presentvalue(self):
        '''
        Computes discounted actual reward at each time point
        with a given scaling x

        averaged determines whether the value is averaged over time or not
        '''
        n_time = self.poprewstate.shape[0] # ladatun tiedoston pituus voi erota mallin n_time:sta
        u = np.zeros((n_time,self.n_pop))
        u[n_time-1,:] = self.poprewstate[n_time-1,:]
        for t in range(n_time-2,-1,-1):
            u[t,:] = self.poprewstate[t,:]+self.gamma*u[t+1,:]

        return u

    def comp_initial_npv(self):
        '''
        Computes discounted actual reward at each time point
        with a given scaling x

        averaged determines whether the value is averaged over time or not
        '''
        real=self.comp_presentvalue()
        u = np.mean(real[1,:])
        
        return u

    def comp_palkkatulo_emp(self):
        demog2=self.empstats.get_demog()
        scalex=demog2/self.alive

        ps = np.empty(self.n_emps)
        for k in range(self.n_emps):
            ps[k] = np.sum(self.infostats_palkkatulo_emp[:,k]*scalex[:,0])

        return ps
        
    def comp_realoptimrew(self,discountfactor=None):
        '''
        Computes discounted actual reward from the start of the episode (rivi 0 ei ole tallennettu, joten alku on rivi 1)
        '''
        if discountfactor is None:
            discountfactor=self.gamma

        discount = discountfactor**np.arange(self.poprewstate.shape[0]-1)

        return np.mean(np.sum(self.poprewstate[1:,:]*discount[:,None],axis=0))

    def comp_cumurewstate(self):
        return np.cumsum(np.mean(self.poprewstate[:,:],axis=1))

    def comp_emp_by_children(self):
        '''
        Laske työttömien osuus lasten lukumäärän mukaan
        '''
        emp_by_children = np.zeros((4,3))
        htv_by_children = np.zeros((4,3))
        for g in range(3):
            if g==0:
                gm = -1
            else:
                gm = g
            mask3 = self.get_childmask(0,gm)
            mask7 = self.get_childmask(1,gm)
            mask18 = self.get_childmask(2,gm)
            mask_none = self.get_childmask(-1,gm)
            emp_by_children[0,g],htv_by_children[0,g] = self.comp_popemployed_ratio(mask3,maxage=50)
            emp_by_children[1,g],htv_by_children[1,g] = self.comp_popemployed_ratio(mask7,maxage=50)
            emp_by_children[2,g],htv_by_children[2,g] = self.comp_popemployed_ratio(mask18,maxage=50)
            emp_by_children[3,g],htv_by_children[3,g] = self.comp_popemployed_ratio(mask_none,maxage=50)

        return emp_by_children,htv_by_children

    def comp_ESI(self,age=25):
        states = [0,1,4,5,6,7,10,11,12,13,14]+([16] if self.motherleave_nonwork_state is not None else [])+([19] if self.fatherleave_nonwork_state is not None else [])
        rate1 = np.zeros(self.n_time)
        rate2 = np.zeros(self.n_time)
        x1 = self.map_age(74)
        for k in range(1,x1):
            elakkeelle = np.sum(self.siirtyneet_det[k,:,3]+self.siirtyneet_det[k,:,2])
            rate1[k] = elakkeelle / (np.sum(self.pysyneet[k,states])+elakkeelle)
            rate2[k] = np.sum(self.siirtyneet_det[k,states,15]) / (np.sum(self.pysyneet[k,states])+elakkeelle)

        prop_left = 1.0                                        
        ex = 0.0
        x0 = self.map_age(age)
        A = np.zeros(self.n_time)
        Aj = np.zeros(self.n_time)
        for k in range(x0,self.n_time):
            A[k] = rate1[k] * prop_left
            Aj[k] = A[k] * self.map_t_to_age(k)
            prop_left = prop_left * (1-rate1[k]-rate2[k])

        ex = np.sum(Aj)/np.sum(A)

        return ex