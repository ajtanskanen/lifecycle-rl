'''

    lifecycle.py

    implements the lifecycle model that predicts how people will act in the presence of
    discrete choice of working or not, and how much to work
    Includes social security and wage dynamics
    
    uses stable baselines 2 
    - can use stable baselines 3 (NOT TESTED)
    - can use self implemented algorithms, including discrete SAC and AC3

    Algorithms:
    0 stable baselines 2
    1 standalone AC3
    2 standalone DSAC
    3 stable baselines 3

    recent

'''

import math
import gymnasium as gym
from gymnasium import spaces, logger, utils, error
from gymnasium.utils import seeding
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import ticker
import gym_unemployment
import h5py
#import tensorflow as tf
from mpl_toolkits.axes_grid1 import make_axes_locatable
from tqdm import tqdm_notebook as tqdm
import os
from . episodestats import EpisodeStats
from . plotstats import PlotStats
from . simstats import SimStats

import profile
import re


#os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # or any {'0', '1', '2'}
#os.environ['OMP_NUM_THREADS'] = '4'  # or any {'0', '1', '2'}
#OMP_NUM_THREADS=4

import warnings

warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=Warning)

# use stable baselines

class Lifecycle():

    def __init__(self,**kwargs):
        '''
        Alusta muuttujat
        '''
        self.initial_parameters()
        self.setup_parameters(**kwargs)

        # alustetaan gym-environment
        if self.minimal:
            self.gym_kwargs={'step': self.timestep,
                'gamma':self.gamma,
                'min_age': self.min_age, 
                #'max_age': self.max_age,
                'plotdebug': self.plotdebug, 
                'min_retirementage': self.min_retirementage, 
                'max_retirementage':self.max_retirementage,
                'reset_exploration_go': self.exploration,
                'reset_exploration_ratio': self.exploration_ratio,
                'perustulomalli': perustulomalli,
                'perustulo': perustulo,
                'universalcredit': self.universalcredit, 
                'osittainen_perustulo': self.osittainen_perustulo, 
                'perustulo_korvaa_toimeentulotuen': self.perustulo_korvaa_toimeentulotuen,
                'startage': self.startage,
                'year': self.year,
                'random_returns': self.random_returns,
                'r_mean': self.r_mean,
                'r_std': self.r_std,
                'investment': self.include_investment,
                'wealth': self.include_wealth,
                'use_utility': self.use_utility,
                'CRRA_eta': self.CRRA_eta,
                'silent': self.silent,
                'include_emtr': self.include_emtr
                }
        else:
            self.gym_kwargs={'step': self.timestep,
                'gamma':self.gamma,
                'random_returns': self.random_returns,
                'min_age': self.min_age, 
                #'max_age': self.max_age,
                'min_retirementage': self.min_retirementage, 
                'max_retirementage':self.max_retirementage,
                'ansiopvraha_kesto300': self.ansiopvraha_kesto300,
                'ansiopvraha_kesto400': self.ansiopvraha_kesto400,
                'ansiopvraha_kesto500': self.ansiopvraha_kesto500,
                'ansiopvraha_toe': self.ansiopvraha_toe,
                'pinkslip':self.include_pinkslip, # ympäristöjen avain
                'include_pinkslip':self.include_pinkslip, # säästömallien avain
                'perustulo': self.perustulo, 
                'universalcredit': self.universalcredit, 
                'karenssi_kesto': self.karenssi_kesto,
                'mortality': self.mortality, 
                'randomness': self.randomness,
                'porrasta_putki': self.porrasta_putki, 
                'porrasta_1askel': self.porrasta_1askel,
                'porrasta_2askel': self.porrasta_2askel, 
                'porrasta_3askel': self.porrasta_3askel,
                'include_putki': self.include_putki, 
                'use_sigma_reduction': self.use_sigma_reduction,
                'plotdebug': self.plotdebug, 
                'save_pop': self.save_pop,
                'include_preferencenoise': self.include_preferencenoise,
                'preferencenoise_level': self.preferencenoise_level,
                'perustulomalli': self.perustulomalli, 
                'osittainen_perustulo':self.osittainen_perustulo,
                'reset_exploration_go': self.exploration,
                'reset_exploration_ratio': self.exploration_ratio,
                'additional_income_tax': self.additional_income_tax,
                'additional_tyel_premium': self.additional_tyel_premium, 
                'additional_paivarahamaksu': self.additional_paivarahamaksu,
                'additional_income_tax_high': self.additional_income_tax_high,
                'additional_kunnallisvero': self.additional_kunnallisvero,
                'additional_vat': self.additional_vat,
                'scale_tyel_accrual': self.scale_tyel_accrual,
                'scale_additional_tyel_accrual': self.scale_additional_tyel_accrual,
                'valtionverotaso': self.valtionverotaso,
                'perustulo_asetettava': self.perustulo_asetettava, 
                'include_halftoe': self.include_halftoe,
                'porrasta_toe': self.porrasta_toe,
                'include_ove': self.include_ove,
                'include_immigration': self.include_immigration,
                'include_emigration': self.include_emigration,
                'unemp_limit_reemp': self.unemp_limit_reemp,
                'extra_ppr': self.extra_ppr,
                'startage': self.startage,
                'investment': self.include_investment,
                'retage70': self.retage70,
                'tulevaaika70': self.tulevaaika70,
                'eak70': self.eak70,
                'yleinen_ansioturva': self.yleinen_ansioturva,
                'kuntoutus': self.kuntoutus,
                'wealth': self.include_wealth,
                'year': self.year,
                'r_mean': self.r_mean,
                'r_std': self.r_std,
                'use_utility': self.use_utility,
                'CRRA_eta': self.CRRA_eta,
                'silent': self.silent,
                'include_emtr': self.include_emtr,
                'ben': self.ben
                }
                
        # Create log dir & results dirs
        self.log_dir = "tmp/" # +str(env_id)
        os.makedirs(self.log_dir, exist_ok=True)
        self.tenb_dir = "tmp/tenb/" # +str(env_id)
        os.makedirs(self.tenb_dir, exist_ok=True)
        os.makedirs("saved/", exist_ok=True)
        os.makedirs("results/", exist_ok=True)
        os.makedirs("best/", exist_ok=True)
        
        self.env = gym.make(self.environment,kwargs=self.gym_kwargs)
        self.n_employment,self.n_acts=self.env.unwrapped.get_n_states()
        self.version = self.env.unwrapped.get_lc_version()
        self.minimal = self.env.unwrapped.get_minimal()
        self.max_age = self.env.unwrapped.get_lc_maxage()
        #print('maxage',self.max_age)

        self.inv_timestep=int(np.round(1/self.timestep)) # pitäisi olla kokonaisluku
        self.n_age = self.max_age-self.min_age+1
        self.n_time = int(np.round((self.n_age-1)*self.inv_timestep))+1

        self.complexmodels = set([4,5,6,7,8,9,10,11,12,104])
        self.minimalmodels = set([0,101])
        self.ptmodels = set([5,6,7,8,9,10,11,12])
        self.recentmodels = set([6,7,8,9,10,11,12])
        self.savings_models = set([101,102,103,104])


        if self.version in self.complexmodels:
            self.min_retirementage=self.env.unwrapped.get_retirementage()

        if self.version==12 and self.show_warnings:
            ohitetut = sorted(k for k in self.annetut_parametrit if k in self.V12_OHITETUT)
            if ohitetut:
                print(f'VAROITUS Lifecycle: v12-ympäristö ei käytä parametreja {ohitetut}; niillä ei ole vaikutusta')

        if self.version in self.ptmodels:
            parttime_actions = self.env.unwrapped.setup_parttime_actions()
        else:
            parttime_actions = None

        self.episodestats=SimStats(self.timestep,self.n_time,self.n_employment,1, 
                                   self.env,self.minimal,self.min_age,self.max_age,self.min_retirementage,
                                   version=self.version,params=self.gym_kwargs,year=self.year,gamma=self.gamma,
                                   silent=self.silent,parttime_actions=parttime_actions,save_pop=self.save_pop,lang=self.lang)
        
        self.plotstats=PlotStats(self.episodestats,self.timestep,self.n_time,self.n_employment,self.n_pop,
                                   self.env,self.minimal,self.min_age,self.max_age,self.min_retirementage,
                                   version=self.version,params=self.gym_kwargs,year=self.year,gamma=self.gamma,
                                   lang=self.lang)
                                   
        self.setup_solver(self.library)
        
                                   
    # Lifecyclen parametrit, joita v12-ympäristön set_parameters ei lue (ks. unemployment_v12_gymnasium.set_parameters)
    V12_OHITETUT = frozenset({'random_returns','porrasta_putki','porrasta_1askel','porrasta_2askel','porrasta_3askel',
        'perustulomalli','osittainen_perustulo','perustulo_korvaa_toimeentulotuen','exploration','exploration_ratio',
        'additional_vat','valtionverotaso','perustulo_asetettava','extra_ppr','startage','investment','wealth',
        'r_mean','r_std','use_utility','CRRA_eta','preferencenoise','include_preferencenoise','preferencenoise_level'})

    def setup_solver(self,use_solver):
        self.runner_sac=False
        self.use_standalone=False
        self.use_sb3=False
        self.use_sb2=False
        self.use_sbx=False
        if use_solver==4: # SBX (JAX) PPO; vaatii sbx-rl:n, ks. runner_sbx
            from .runner_sbx import runner_sbx
            self.use_sbx=True
        elif use_solver==2: # WIP
            from .runner_sac import runner_SAC
            self.runner_sac=True
        elif use_solver==3: # does not implement ACKTR, my own there
            from .runner_stablebaselines3 import runner_stablebaselines3
            self.use_sb3=True
        elif use_solver==1: # A2C with GRU, fast
            from .runner_standalone_a3c import runner_standalone
            self.use_standalone=True
        else:
            from .runner_stablebaselines2_v2 import runner_stablebaselines2 # newer, roughly 13 p/s, allows larger simulations
            #from .runner_stablebaselines2 import runner_stablebaselines2 # older, roughly 11 p/s
            self.use_sb2=True

        if self.runner_sac:
            if not self.silent:
                print("runner SAC")
            #self.runner=runner_SAC("Q"+self.environment,self.gamma,self.timestep,self.n_time,self.n_pop,
            #     self.minimal,self.min_age,self.max_age,self.min_retirementage,self.year,self.episodestats,self.gym_kwargs,self.version)
            self.runner=runner_SAC(self.environment,self.gamma,self.timestep,self.n_time,self.n_pop,
                 self.minimal,self.min_age,self.max_age,self.min_retirementage,self.year,self.episodestats,self.gym_kwargs,self.version)
        elif self.use_standalone:
            if not self.silent:
                print("runner standalone")
            self.runner=runner_standalone(self.environment,self.gamma,self.timestep,self.n_time,self.n_pop,
                 self.minimal,self.min_age,self.max_age,self.min_retirementage,self.year,self.episodestats,self.gym_kwargs,self.version,self.processes)
        elif self.use_sbx:
            if not self.silent:
                print("runner SBX")
            self.runner=runner_sbx(self.environment,self.gamma,self.timestep,self.n_time,self.n_pop,
                 self.minimal,self.min_age,self.max_age,self.min_retirementage,self.year,self.episodestats,self.gym_kwargs,self.version)
        elif self.use_sb3:
            if not self.silent:
                print("runner SB3")
            self.runner=runner_stablebaselines3(self.environment,self.gamma,self.timestep,self.n_time,self.n_pop,
                 self.minimal,self.min_age,self.max_age,self.min_retirementage,self.year,self.episodestats,self.gym_kwargs,self.version)
        else:
            if not self.silent:
                print("runner SB2")
            self.runner=runner_stablebaselines2(self.environment,self.gamma,self.timestep,self.n_time,self.n_pop,
                 self.minimal,self.min_age,self.max_age,self.min_retirementage,self.year,self.episodestats,self.gym_kwargs,self.version,self.processes)
        

    def initial_parameters(self):
    
        self.min_age = 18
        self.max_age = 75

        self.figformat='pdf'
        self.minimal=False
        self.timestep=0.25
        self.year=2018
        
        self.profile=False
        
        self.lang='Finnish'
        
        if self.minimal:
            self.min_retirementage=63.5
        else:
            self.min_retirementage=63
        
        self.max_retirementage=68
        self.n_pop = 1000
        self.callback_minsteps = 1_000

        # apumuuttujia
        self.gamma = 0.92 ** 0.25 # timestep täällä tai muuten RL-algoritmi ei saa sitä
        self.karenssi_kesto = None # None: ympäristön oletus (45 pv)
        self.include_investment = False
        self.include_wealth = False
        self.plotdebug=False
        self.include_pinkslip=True
        self.mortality=True
        self.universalcredit=False
        self.perustulo=False
        self.perustulo_korvaa_toimeentulotuen=False
        self.perustulomalli=None
        self.ansiopvraha_kesto300=None
        self.ansiopvraha_kesto400=None
        self.ansiopvraha_kesto500=None
        self.include_putki=None
        self.ansiopvraha_toe=None
        self.environment=None #'unemployment-v0'
        self.include_preferencenoise=False
        self.preferencenoise_level=None # None: ympäristön oma preferencenoise_std
        self.porrasta_putki=True
        self.porrasta_1askel=True
        self.porrasta_2askel=True
        self.porrasta_3askel=True
        self.osittainen_perustulo=True
        self.additional_income_tax=0.0
        self.additional_tyel_premium=0.0
        self.additional_paivarahamaksu=0.0
        self.additional_kunnallisvero=0.0
        self.additional_income_tax_high=0.0
        self.additional_vat=0.0
        self.scale_tyel_accrual=False
        self.scale_additional_tyel_accrual=0
        self.perustulo_asetettava=None
        self.valtionverotaso=None
        self.include_halftoe=None
        self.porrasta_toe=None
        self.include_ove=True
        self.include_immigration=True # maahanmuuttajat (v12): osa elinkaarista alkaa saapumisiässä ilman työhistoriaa
        self.include_emigration=True # maastamuutto (v12): tila ulkomailla, työeläke maksetaan ulkomaille, kantaväestö voi palata
        self.unemp_limit_reemp=True
        self.extra_ppr=0
        self.startage=self.min_age
        self.use_sigma_reduction=True
        self.silent=False
        self.show_warnings=False # True: tulostetaan varoitukset ohitetuista parametreista
        self.exploration=False
        self.exploration_ratio=0.10
        self.randomness=True
        self.include_emtr = False
        self.library = 0
        self.processes = 10
        self.retage70 = 0
        self.tulevaaika70 = True
        self.eak70 = True
        self.kuntoutus = 0 # tk-siirtymän puolittava kuntoutus: 1 = kaikki, 2 = alle 55-vuotiaat
        self.yleinen_ansioturva = False # universaali työttömyysturva
        
        self.random_returns=False
        self.r_mean=0.0
        self.r_std=0
        self.CRRA_eta=1.5
        self.use_utility=0 # log; 1 CRRA

        self.ben=None
        self.save_pop=False
        
    def setup_parameters(self,**kwargs):
        if 'kwargs' in kwargs:
            kwarg=kwargs['kwargs']
        else:
            kwarg=kwargs

        tuntemattomat = []
        self.annetut_parametrit = {}
        for key, value in kwarg.items():
            if key=='profile':
                if value is not None:
                    self.profile=value
            elif key=='retage70':
                if value is not None:
                    self.retage70=value
            elif key=='tulevaaika70':
                if value is not None:
                    self.tulevaaika70=value                    
            elif key=='kuntoutus': # 1 = kaikki, 2 = alle 55-vuotiaat
                if value is not None:
                    self.kuntoutus=int(value)
            elif key=='yleinen_ansioturva':
                if value is not None:
                    self.yleinen_ansioturva=value
            elif key=='eak70':
                if value is not None:
                    self.eak70=value
            elif key=='processes':
                if value is not None:
                    self.processes=value
                    print('processes',self.processes)
            elif key=='save_pop':
                if value is not None:
                    self.save_pop=value
            elif key=='universalcredit':
                if value is not None:
                    self.universalcredit=value
            elif key=='callback_minsteps':
                if value is not None:
                    self.callback_minsteps=value
            elif key=='random_returns':
                if value is not None:
                    self.random_returns=value
            elif key=='use_utility':
                if value is not None:
                    self.use_utility=value
            elif key=='CRRA_eta':
                if value is not None:
                    self.CRRA_eta=value
            elif key=='use_utility':
                if value is not None:
                    self.use_utility=value
            elif key=='investment':
                if value is not None:
                    self.include_investment=value
            elif key=='wealth':
                if value is not None:
                    self.include_wealth=value
            elif key=='library':
                if value is not None:
                    self.library=value
            elif key=='r_std':
                if value is not None:
                    self.r_std=value
            elif key=='r_mean':
                if value is not None:
                    self.r_mean=value
            elif key=='extra_ppr':
                if value is not None:
                    self.extra_ppr=value
            elif key=='karenssi_kesto':
                if value is not None:
                    self.karenssi_kesto=value
            elif key=='additional_income_tax':
                if value is not None:
                    self.additional_income_tax=value
            elif key=='additional_tyel_premium':
                if value is not None:
                    self.additional_tyel_premium=value
            elif key=='additional_paivarahamaksu': # työntekijän sairausvakuutuksen päivärahamaksun muutos
                if value is not None:
                    self.additional_paivarahamaksu=value
            elif key=='additional_kunnallisvero':
                if value is not None:
                    self.additional_kunnallisvero=value
            elif key=='additional_income_tax_high':
                if value is not None:
                    self.additional_income_tax_high=value
            elif key=='additional_vat':
                if value is not None:
                    self.additional_vat=value
            elif key=='valtionverotaso':
                if value is not None:
                    self.valtionverotaso=value
            elif key=='perustulo_asetettava':
                if value is not None:
                    self.perustulo_asetettava=value
            elif key=='perustulomalli':
                if value is not None:
                    self.perustulomalli=value
            elif key=='perustulo':
                if value is not None:
                    self.perustulo=value
            elif key=='timestep':
                if value is not None:
                    self.timestep=value
            elif key=='perustulo_korvaa_toimeentulotuen':
                if value is not None:
                    self.perustulo_korvaa_toimeentulotuen=value
            elif key=='osittainen_perustulo':
                if value is not None:
                    self.osittainen_perustulo=value
            elif key=='plotdebug':
                if value is not None:
                    self.plotdebug=value
            elif key in ('pinkslip','include_pinkslip'): # ympäristön avain on 'pinkslip'
                if value is not None:
                    self.include_pinkslip=value
            elif key=='include_putki':
                if value is not None:
                    self.include_putki=value
            elif key=='mortality':
                if value is not None:
                    self.mortality=value
            elif key=='randomness':
                if value is not None:
                    self.randomness=value
            elif key=='ansiopvraha_kesto300':
                if value is not None:
                    self.ansiopvraha_kesto300=value
            elif key=='ansiopvraha_kesto400':
                if value is not None:
                    self.ansiopvraha_kesto400=value
            elif key=='ansiopvraha_kesto500':
                if value is not None:
                    self.ansiopvraha_kesto500=value
            elif key=='exploration':
                if value is not None:
                    self.exploration=value
            elif key=='exploration_ratio':
                if value is not None:
                    self.exploration_ratio=value
            elif key=='ansiopvraha_toe':
                if value is not None:
                    self.ansiopvraha_toe=value
            elif key=='porrasta_putki':
                if value is not None:
                    self.porrasta_putki=value
            elif key=='porrasta_1askel':
                if value is not None:
                    self.porrasta_1askel=value
            elif key=='porrasta_2askel':
                if value is not None:
                    self.porrasta_2askel=value
            elif key=='porrasta_3askel':
                if value is not None:
                    self.porrasta_3askel=value
            elif key in ('preferencenoise','include_preferencenoise'):
                if value is not None:
                    self.include_preferencenoise=value
            elif key=='preferencenoise_level':
                if value is not None:
                    self.preferencenoise_level=value
            elif key=='scale_tyel_accrual':
                if value is not None:
                    self.scale_tyel_accrual=value
            elif key=='scale_additional_tyel_accrual':
                if value is not None:
                    self.scale_additional_tyel_accrual=value
            elif key=='gamma':
                if value is not None:
                    self.gamma=value
            elif key=='lang':
                if value is not None:
                    self.lang=value
            elif key=='min_retirementage':
                if value is not None:
                    self.min_retirementage=value
            elif key=='max_retirementage':
                if value is not None:
                    self.max_retirementage=value
            elif key=='env':
                if value is not None:
                    self.environment=value
            elif key=='use_sigma_reduction':
                if value is not None:
                    self.use_sigma_reduction=value
            elif key=='include_emtr':
                if value is not None:
                    self.include_emtr=value
            elif key=='include_halftoe':
                if value is not None:
                    self.include_halftoe=value
            elif key=='porrasta_toe':
                if value is not None:
                    self.porrasta_toe=value
            elif key=='include_ove':
                if value is not None:
                    self.include_ove=value
            elif key=='include_immigration':
                if value is not None:
                    self.include_immigration=value
            elif key=='include_emigration':
                if value is not None:
                    self.include_emigration=value
            elif key=='unemp_limit_reemp':
                if value is not None:
                    self.unemp_limit_reemp=value
            elif key=='startage':
                if value is not None:
                    self.startage=value
            elif key=='min_age':
                if value is not None:
                    self.min_age=value
            #elif key=='max_age':
            #    if value is not None:
            #        self.max_age=value
            elif key=='silent':
                if value is not None:
                    self.silent=value
            elif key=='show_warnings':
                if value is not None:
                    self.show_warnings=value
            elif key=='year':
                if value is not None:
                    self.year=value
            elif key=='use_tianshou':
                if value is not None:
                    self.use_tianshou=value
            elif key=='ben':
                if value is not None:
                    self.ben=value
            elif key in ('kwargs',):
                pass
            else:
                tuntemattomat.append(key)
            if value is not None:
                self.annetut_parametrit[key]=value

        if tuntemattomat and self.show_warnings:
            print(f'VAROITUS Lifecycle: tuntemattomat parametrit ohitetaan: {tuntemattomat}') # warnings on vaimennettu tässä moduulissa
             
    def explain(self):
        '''
        Tulosta laskennan parametrit
        '''
        self.env.unwrapped.explain()
        #print('Parameters of lifecycle:\ntimestep {}\ngamma {} per anno\nmin_age {}\nmax_age {}\nmin_retirementage {}'.format(self.timestep,self.gamma,self.min_age,self.max_age,self.min_retirementage))
        #print('max_retirementage {}\nansiopvraha_kesto300 {}\nansiopvraha_kesto400 {}\nansiopvraha_toe {}'.format(self.max_retirementage,self.ansiopvraha_kesto300,self.ansiopvraha_kesto400,self.ansiopvraha_toe))
        #print('perustulo {}\nkarenssi_kesto {}\nmortality {}\nrandomness {}'.format(self.perustulo,self.karenssi_kesto,self.mortality,self.randomness))
        #print('include_putki {}\ninclude_pinkslip {}\n'.format(self.include_putki,self.include_pinkslip))

    def map_age(self,age,start_zero=False):
        if start_zero:
            return int((age)*self.inv_timestep)
        else:
            return int((age-self.min_age)*self.inv_timestep)            

    def map_t(self,t,start_zero=False):
        return self.min_age+t*self.timestep

    def get_initial_reward(self,startage=None):
        return self.episodestats.get_initial_reward(startage=startage)
   
    def get_reward(self):
        return self.episodestats.get_reward()
   
    def render(self,load=None,figname=None,grayscale=False):
        if load is not None:
            self.episodestats.load_sim(load)
            self.plotstats.render(figname=figname,grayscale=grayscale)
        else:
            self.plotstats.render(figname=figname,grayscale=grayscale)
            #self.episodestats.render(figname=figname,grayscale=grayscale)

    def render_groups(self,load=None,figname=None,grayscale=False):
        if load is not None:
            self.episodestats.load_sim(load)
            self.plotstats.render_groups(figname=figname,grayscale=grayscale)
        else:
            self.plotstats.render_groups(figname=figname,grayscale=grayscale)

    def render_dist(self,load=None,figname=None,grayscale=False):
        if load is not None:
            self.episodestats.load_sim(load)
            self.plotstats.render_dist(figname=figname,grayscale=grayscale)
        else:
            self.plotstats.render_dist(figname=figname,grayscale=grayscale)

    def render_reward(self,load=None,figname=None):
        if load is not None:
            self.episodestats.load_sim(load)
            
        dr,ndr = self.episodestats.get_reward(recomp=False)
        #print('average_discounted_reward',dr)
        #print('average_undiscounted_reward',ndr)

        return dr,ndr

    def render_reward_trajectory(self,load=None,figname=None):
        if load is not None:
            self.episodestats.load_sim(load)
            
        return self.episodestats.get_reward_trajectory()

    def render_laffer(self,load=None,figname=None,include_retwork=True,grouped=False,g=0):
        if load is not None:
            self.episodestats.load_sim(load)
            
        rew=self.episodestats.comp_total_reward()
        labels=self.episodestats.labels
            
        q=self.episodestats.comp_budget()
        if include_retwork:
            tyotulosumma=q[labels['tyotulosumma']]
        else:
            tyotulosumma=q[labels['tyotulosumma eielakkeella']]
        
        if grouped:
            q2=self.episodestats.comp_participants_by_group(include_retwork=include_retwork,g=g)
        else:
            q2=self.episodestats.comp_participants(include_retwork=include_retwork,grouped=False)

        htv=q2[labels['palkansaajia']]
        kokotyossa,osatyossa,tyot=self.episodestats.comp_employment_groupstats(g=g,include_retwork=include_retwork,grouped=grouped)
        palkansaajia=kokotyossa+osatyossa
        osatyossa=osatyossa/palkansaajia
        
        muut_tulot=q[labels['muut tulot']]
        kiila,qc=self.episodestats.comp_verokiila()
        kiila2,qcb=self.episodestats.comp_verokiila_kaikki_ansiot()
            
        tyollaste,_=self.episodestats.comp_employed_aggregate(grouped=grouped,g=g)
        tyotaste=self.episodestats.comp_unemployed_aggregate(grouped=grouped,g=g)
        menot={}
        menot['etuusmeno']=q[labels['etuusmeno']]
        menot['tyottomyysmenot']=q[labels['ansiopvraha']]
        menot['kokoelake']=q[labels['kokoelakemeno']]
        menot['asumistuki']=q[labels['asumistuki']]
        menot['toimeentulotuki']=q[labels['toimeentulotuki']]
        menot['muutmenot']=q[labels['opintotuki']]+q[labels['isyyspaivaraha']]+q[labels['aitiyspaivaraha']]+q[labels['sairauspaivaraha']]+q.get(labels['perustulo'],0.0)+q[labels['kotihoidontuki']]
            
        return rew,tyotulosumma,q[labels['verot+maksut']],htv,muut_tulot,kiila,tyollaste,tyotaste,palkansaajia,osatyossa,kiila2,menot
   
    def load_sim(self,load=None):
        self.episodestats.load_sim(load)

    @staticmethod
    def paivita_intensiteetit(vuodet=range(2018,2027),tulokset='results/results_PPO_SBX_{vuosi}_combined',
                              muut='muut{vuosi}.csv',datafile=None,kohde=None):
        '''
        Päivittää v12-mallin siirtymäintensiteetit simulointituloksista, sama kuin muistikirja konversio_v12.ipynb:
          (1) laskee jokaisen vuoden tuloksista vanhempainvapaa- ja sairauspäivärahaosuudet (get_muut) csv-tiedostoihin
          (2) kopioi osuudet intensiteettidata.xlsx:ään (paivita_muut_data)
          (3) laskee intensiteetit ja kirjoittaa ne tiedostoon econogym/gym_unemployment/envs/intensities_v12.py

        Kutsutaan run20xxsbx-ajojen lopussa hakemistossa fitting/v12 (./v12_runner.py --intensities); ei tarvitse
        Lifecycle-oliota. Käyttää kaikkien vuosien viimeisimpiä simulointituloksia.
        Python-ympäristössä pitää olla openpyxl:
            python -c "from lifecycle_rl import Lifecycle; Lifecycle.paivita_intensiteetit()"

        Lähtötiedot tarkistetaan ennen laskentaa. Excel-tiedostoa muutetaan kopiossa, joka korvaa alkuperäisen vasta,
        kun intensiteetit on kirjoitettu, joten virhe ei jätä tiedostoja puolivalmiiksi. Uudet intensiteetit tulevat
        voimaan seuraavaksi käynnistettävissä ajoissa.

        vuodet: kaikki intensities_v12.py:n vuodet (2027- käyttää viimeisen vuoden taulukoita)
        tulokset, muut: tulos- ja csv-tiedostojen nimet, {vuosi} korvataan vuodella
        datafile, kohde: intensiteettidata.xlsx ja intensities_v12.py, oletuksena econogymin tiedostot
        Palauttaa kirjoitetun intensiteettitiedoston polun.
        '''
        import datetime
        import shutil
        try:
            from gym_unemployment.envs.intensity import intensiteetit_v12
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError(f'paivita_intensiteetit: {e}. Python-ympäristössä pitää olla openpyxl.') from e

        vuodet = list(vuodet)
        datafile = intensiteetit_v12.DATAFILE if datafile is None else os.path.abspath(datafile)
        kohde = intensiteetit_v12.INTENSITIES_FILE if kohde is None else os.path.abspath(kohde)
        lukko = os.path.join(os.path.dirname(datafile),'~$'+os.path.basename(datafile)) # Excelin lukkotiedosto

        def tarkista_excel():
            if os.path.exists(lukko):
                raise RuntimeError(f'{datafile} on auki Excelissä: sulje se ja aja rutiini uudelleen')

        tarkista_excel()
        puuttuu = [t for t in (tulokset.format(vuosi=y) for y in vuodet) if not os.path.exists(t)]
        if puuttuu:
            raise FileNotFoundError('tulostiedostot puuttuvat: '+', '.join(puuttuu))

        cc = Lifecycle(env='unemployment-v12',minimal=False,mortality=True,perustulo=False,library=4,silent=True)
        cc.episodestats.set_group_scaling(False) # get_muut käyttää simuloituja osuuksia ilman ryhmäpainoja
        for y in vuodet:
            tiedosto = tulokset.format(vuosi=y)
            aika = datetime.datetime.fromtimestamp(os.path.getmtime(tiedosto)).strftime('%d.%m.%Y klo %H.%M')
            print(f'{y}: {tiedosto}, simuloitu {aika}')
            cc.load_sim(tiedosto)
            cc.episodestats.get_muut(csv=muut.format(vuosi=y))

        tarkista_excel()
        muokattu = os.path.getmtime(datafile)
        kopio = datafile[:-len('.xlsx')]+f'_{os.getpid()}.xlsx' # oma kopio, jos kaksi ajoa päättyy yhtä aikaa
        try:
            shutil.copy2(datafile,kopio)
            for y in vuodet:
                intensiteetit_v12.paivita_muut_data(y,muut.format(vuosi=y),datafile=kopio)
            laskenta = intensiteetit_v12.Intensiteetit(datafile=kopio,ulkopuoliset_opiskelijoiksi=True)
            tarkista_excel()
            if os.path.getmtime(datafile) != muokattu:
                raise RuntimeError(f'{datafile} muuttui laskennan aikana: aja rutiini uudelleen')
            laskenta.kirjoita_intensities(vuodet,tiedosto=kohde)
            os.replace(kopio,datafile)
        finally:
            if os.path.exists(kopio):
                os.remove(kopio)
        print('päivitetty',datafile)

        return kohde
   
    def run_optimize_x(self,target,results,n,startn=0,averaged=True):
        self.episodestats.run_optimize_x(target,results,n,startn=startn,averaged=averaged)
   
    def run_dummy(self,strategy='emp',debug=False,pop=None):
        '''
        Lasketaan työllisyysasteet ikäluokittain satunnaisella politiikalla
        hyödyllinen unemp-envin profilointiin
        '''
        
        self.n_pop=pop

        self.episodestats.reset(self.timestep,self.n_time,self.n_employment,self.n_pop,
                                self.env,self.minimal,self.min_age,self.max_age,self.min_retirementage,self.year)
        if pop is not None:
            self.n_pop=pop

        print('simulating...')
        tqdm_e = tqdm(range(int(self.n_pop)), desc='Population', leave=True, unit=" p")
        
        self.env.seed(1234) 
        state = self.env.reset()
        age=self.min_age
        p=np.zeros(self.n_pop)
        n_cpu=1
        n=0
        pop_num=np.array([k for k in range(n_cpu)])
        v=2 # versio
        while n<self.n_pop:
            #print('agent {}'.format(n))
            tqdm_e.update(1)
            tqdm_e.set_description("Pop " + str(n))
            
            done=False
            pop_num[0]=n
            
            while not done:
                if v==1:
                    emp,_,_,_,age=self.env.unwrapped.state_decode(state) # current employment state
                elif v==3:
                    emp,_,_,_,age,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_=self.env.unwrapped.state_decode(state) # current employment state
                else:
                    emp,_,_,_,age,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_=self.env.unwrapped.state_decode(state) # current employment state            

                if strategy=='random':
                    act=np.random.randint(3)
                elif strategy=='emp':
                    if age>=self.min_retirementage:
                        if emp!=2:
                            act=2
                        else:
                            act=0
                    else:
                        if emp==0:
                            act=1
                        else:
                            act=0
                elif strategy=='unemp':
                    if age>=self.retirement_age:
                        if emp!=2:
                            act=2
                        else:
                            act=0
                    else:
                        if emp==1:
                            act=1
                        else:
                            act=0
                elif strategy=='alt':
                    if age>=self.min_retirementage:
                        if emp!=2:
                            act=2
                        else:
                            act=0
                    else:
                        act=1

                newstate,r,terminated,truncated,_=self.env.step(act)
                done = terminated or truncated
                
                if done:
                    n=n+1
                    if debug:
                        print('done')
                    newstate=self.env.reset()
                    break
                else:
                    self.episodestats.add(pop_num[0],act,r,state,newstate,debug=debug)
                    
                state=newstate

    def compare_with(self,cc2,label1='vaihtoehto',label2='perus',figname=None,grayscale=False,dash=True):
        '''
        compare_with

        compare results obtained another model
        '''
        self.plotstats.compare_with(cc2,label1=label1,label2=label2,grayscale=grayscale,figname=figname,dash=dash,to_latex=False)

    def compare_against(self,cc2,label1='vaihtoehto',label2='perus',figname=None,grayscale=False,gender=False,g=0):
        '''
        compare_with

        compare results obtained another model
        '''
        self.plotstats.compare_against(cc2,cctext=label1,selftext=label2,grayscale=grayscale,gender=gender,g=g)

    def compare_against_gender(self,cc2,label1='vaihtoehto',label2='perus',figname=None,grayscale=False,to_latex=True):
        '''
        compare_with

        compare results obtained another model
        '''
        self.plotstats.compare_against_gender(cc2,cctext=label1,selftext=label2,grayscale=grayscale,to_latex=to_latex)
        

    def run_results(self,steps=100,pop=1_000,rlmodel='acktr',
               save='saved/perusmalli',debug=False,simut='simut',results='results/simut_res',
               stats='results/simut_stats',deterministic=False,train=True,predict=True,
               batch=1,cont=False,start_from=None,callback_minsteps=None,
               verbose=1,max_grad_norm=None,learning_rate=0.25,log_interval=10,
               learning_schedule='linear',vf=None,arch=None,gae_lambda=None,
               startage=None,processes=None,entcoef=None,nstep=None,normalize_advantage=None,head_mask=False,n_cpu=None,device=None):
   
        '''
        run_results

        train a model based on a protocol, and then simulate it
        plot results if needed
        '''
        
        if self.plotdebug:
            debug=True
            self.runner.check_env(self.env)

        if processes is None:
            processes=self.processes
   
        self.n_pop=pop
        if callback_minsteps is not None:
            self.callback_minsteps=callback_minsteps

        if train: 
            print('train...')
            if cont:
                self.train_protocol(rlmodel=rlmodel,steps=steps,verbose=verbose,
                                  debug=debug,save=save,batch=batch,
                                  cont=cont,start_from=start_from,
                                  max_grad_norm=max_grad_norm,learning_rate=learning_rate,log_interval=log_interval,
                                  learning_schedule=learning_schedule,vf=vf,arch=arch,gae_lambda=gae_lambda,processes=processes,
                                  entcoef=entcoef,nstep=nstep,normalize_advantage=normalize_advantage,head_mask=head_mask,n_cpu=n_cpu,device=device)
            else:
                self.train_protocol(rlmodel=rlmodel,steps=steps,verbose=verbose,
                                 debug=debug,batch=batch,cont=cont,
                                 save=save,
                                 max_grad_norm=max_grad_norm,learning_rate=learning_rate,log_interval=log_interval,
                                 learning_schedule=learning_schedule,vf=vf,arch=arch,gae_lambda=gae_lambda,processes=processes,
                                 entcoef=entcoef,nstep=nstep,normalize_advantage=normalize_advantage,head_mask=head_mask,n_cpu=n_cpu,device=device)
        if predict:
            #print('predict...')
            self.predict_protocol(pop=pop,rlmodel=rlmodel,load=save,startage=startage,
                          debug=debug,deterministic=deterministic,results=results,arch=arch,processes=processes)
          
    def train_protocol(self,steps=2_000_000,rlmodel='acktr',
               debug=False,batch=1,cont=False,log_interval=10,
               start_from=None,save='best3',verbose=1,max_grad_norm=None,
               learning_rate=0.25,learning_schedule='linear',vf=None,arch=None,gae_lambda=None,processes=None,
               entcoef=None,nstep=None,normalize_advantage=None,head_mask=False,n_cpu=None,device=None):
        '''
        train_protocol

        Opettaa mallin (cont=True: jatkaa mallista start_from) ja tallentaa sen nimelle save,
        jota predict_protocol simuloi.
        '''
        
        # device välitetään vain asetettuna: muiden kirjastojen runnerit eivät tunne sitä
        device_kwargs={} if device is None else {'device':device}

        if cont:
            self.runner.train(steps=steps,cont=cont,rlmodel=rlmodel,save=save,batch=batch,debug=debug,
                        start_from=start_from,use_callback=False,use_vecmonitor=False,
                        log_interval=log_interval,verbose=1,vf=vf,arch=arch,gae_lambda=gae_lambda,
                        max_grad_norm=max_grad_norm,learning_rate=learning_rate,learning_schedule=learning_schedule,processes=processes,entcoef=entcoef,nstep=nstep,normalize_advantage=normalize_advantage,head_mask=head_mask,n_cpu=n_cpu,**device_kwargs)
        else:
            self.runner.train(steps=steps,cont=False,rlmodel=rlmodel,save=save,batch=batch,debug=debug,vf=vf,arch=arch,
                        use_callback=False,use_vecmonitor=False,log_interval=log_interval,verbose=1,gae_lambda=gae_lambda,
                        max_grad_norm=max_grad_norm,learning_rate=learning_rate,learning_schedule=learning_schedule,processes=processes,entcoef=entcoef,nstep=nstep,normalize_advantage=normalize_advantage,head_mask=head_mask,n_cpu=n_cpu,**device_kwargs)

    def predict_protocol(self,pop: float=1_00,rlmodel: str='acktr',results: str='results/simut_res',arch=None,
                         load: str='saved/malli',debug: bool=False,deterministic: bool=False,startage: float=None,processes: int=None,nstep: int=None):
        '''
        predict_protocol

        simulate the three models obtained from run_protocol
        '''

        print('pop_protocol',pop)
 
        def run_sim():
            print('simulate... SIC! processes', processes)
            self.runner.simulate(pop=pop,rlmodel=rlmodel,debug=debug,arch=arch,
                        load=load,save=results,deterministic=deterministic,startage=startage,processes=processes)
 
        # simulate the saved best
        #if self.profile:
        #    profile.run('run_sim()')
        #else:
        print('run_sim')
        run_sim()
        

    def run_distrib(self,n=5,steps=100,pop=1_000,rlmodel='acktr',
               save='saved/distrib_base_',debug=False,simut='simut',results='results/distrib_',
               deterministic=False,train=True,predict=True,batch=1,cont=False,
               start_from=None,callback_minsteps=None,
               stats_results='results/distrib_stats',startn=None,verbose=1,
               learning_rate=0.25,learning_schedule='linear',log_interval=100,entcoef=None,nstep=None,normalize_advantage=None,head_mask=False,n_cpu=None):
   
        '''
        run_verify

        train a model based on a protocol, and then simulate it
        plot results if needed
        '''
   
        if startn is None:
            startn=0
    
        self.n_pop=pop

        # repeat simulation n times
        for num in range(startn,n):
            bestname2=save+'_'+str(100+num)
            results2=results+'_'+str(100+num)
            print('computing {}'.format(num))
        
            self.run_results(steps=steps,pop=pop,rlmodel=rlmodel,
               save=bestname2,debug=debug,simut=simut,results=results2,
               deterministic=deterministic,train=train,predict=predict,
               batch=batch,cont=cont,start_from=start_from,
               callback_minsteps=callback_minsteps,verbose=verbose,learning_rate=learning_rate,
               learning_schedule=learning_schedule,log_interval=log_interval,entcoef=entcoef,nstep=nstep,normalize_advantage=normalize_advantage,head_mask=head_mask,n_cpu=n_cpu)

        #self.render_distrib(load=results,n=n,stats_results=stats_results)
            
    def comp_distribs(self,load=None,n=1,startn=0,stats_results='results/distrib_stats',singlefile=False):
        if load is None:
            return
            
        self.episodestats.run_simstats(load,stats_results,n,startn=startn,singlefile=singlefile)

    def render_distrib(self,stats_results='results/distrib_stats',figname=None):
        self.plotstats.plot_simstats(stats_results,figname=figname)

        # gather results ...
        #if plot:
        #    print('plot')
            
    def compare_distrib(self,filename1,filename2,n=1,label1='perus',label2='vaihtoehto',figname=None):
        self.plotstats.compare_simstats(filename1,filename2,label1=label1,label2=label2,figname=figname)

    def plot_rewdist(self,age=20,sum=False,all=False):
        t=self.map_age(age)
        self.plotstats.plot_rewdist(t=t,sum=sum,all=all)

    def plot_saldist(self,age=20,sum=False,all=False,n=10):
        t=self.map_age(age)
        self.plotstats.plot_saldist(t=t,sum=sum,all=all,n=n)

    def plot_RL_act(self,t,rlmodel='acktr',load='perus',debug=True,deterministic=True,
                        n_palkka=80,n_emppalkka=80,deltapalkka=1000,deltaemppalkka=1000,n_elake=40,deltaelake=1500,
                        hila_palkka0=0,min_pension=0,deltapalkka_old=None,deltaemppalkka_old=None):
        model,env,n_cpu=self.runner.setup_model(rlmodel=rlmodel,load=load,debug=debug)
        RL_unemp=self.RL_simulate_V(model,env,t,emp=0,deterministic=deterministic,n_palkka=n_palkka,n_emppalkka=n_emppalkka,
                        deltapalkka=deltapalkka,deltaemppalkka=deltaemppalkka,n_elake=n_elake,deltaelake=deltaelake,
                        min_wage=min_wage,min_pension=min_pension,deltapalkka_old=deltapalkka_old,deltaemppalkka_old=deltaemppalkka_old)
        RL_emp=self.RL_simulate_V(model,env,t,emp=1,deterministic=deterministic,n_palkka=n_palkka,n_emppalkka=n_emppalkka,
                        deltapalkka=deltapalkka,deltaemppalkka=deltaemppalkka,n_elake=n_elake,deltaelake=deltaelake,
                        min_wage=min_wage,min_pension=min_pension,deltapalkka_old=deltapalkka_old,deltaemppalkka_old=deltaemppalkka_old)
        self.plot_img(RL_emp,xlabel="Pension",ylabel="Wage",title='Töissä')
        self.plot_img(RL_unemp,xlabel="Pension",ylabel="Wage",title='Työttömänä')
        self.plot_img(RL_emp-RL_unemp,xlabel="Pension",ylabel="Wage",title='Työssä-Työtön')

    def get_RL_act(self,t,emp=0,time_in_state=0,rlmodel='acktr',load='perus',debug=True,deterministic=True,
                        n_palkka=80,n_emppalkka=80,deltapalkka=1000,deltaemppalkka=1000,n_elake=40,deltaelake=1500,
                        min_wage=1000,min_pension=0,deltapalkka_old=None,deltaemppalkka_old=None):
        model,env,n_cpu=self.runner.setup_model(rlmodel=rlmodel,load=load,debug=debug)
        return self.RL_simulate_V(model,env,t,emp=emp,deterministic=deterministic,time_in_state=time_in_state,
                        n_palkka=n_palkka,n_emppalkka=n_emppalkka,deltapalkka=deltapalkka,deltaemppalkka=deltaemppalkka,
                        n_elake=n_elake,deltaelake=deltaelake,min_wage=min_wage,min_pension=min_pension,
                        deltapalkka_old=deltapalkka_old,deltaemppalkka_old=deltaemppalkka_old)

    def get_rl_act(self,t,emp=0,time_in_state=0,rlmodel='acktr',load='perus',debug=True,deterministic=True):
        model,env,n_cpu=self.runner.setup_model(rlmodel=rlmodel,load=load,debug=debug)
        return self.RL_pred_act(model,env,t,emp=emp,deterministic=deterministic,time_in_state=time_in_state)

    def plot_img(self,img,xlabel="Eläke",ylabel="Palkka",title="Employed",
                    vmin=None,vmax=None,figname=None):
        fig, ax = plt.subplots()
        #im = ax.imshow(img,interpolation='none',aspect='equal',origin='lower',resample=False,alpha=0)
        #img = ax.pcolor(img)
        if vmin is not None:
            heatmap = ax.pcolor(img,vmax=vmax,cmap='gray')
        else:
            heatmap = ax.pcolor(img) 
        fig.colorbar(heatmap,ax=ax)        
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        plt.title(title)
        plt.show()

    def plot_img_old(self,img,xlabel="Eläke",ylabel="Palkka",title="Employed"):
        fig, ax = plt.subplots()
        im = ax.imshow(img,origin='lower')
        heatmap = plt.pcolor(img) 
        plt.colorbar(heatmap)        
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        plt.title(title)
        plt.show()
        
    def plot_twoimg(self,img1,img2,xlabel="Pension",ylabel1="Wage",ylabel2="",title1="Employed",title2="Employed",
                    vmin=None,vmax=None,figname=None,show_results=True,alpha=None):
        fig, axs = plt.subplots(ncols=2)
        if alpha is None:
            alpha=1.0
        if vmin is not None:
            im0 = axs[0].pcolor(img1,vmin=vmin,vmax=vmax,cmap='gray',alpha=alpha,linewidth=0,rasterized=True)
        else:
            im0 = axs[0].pcolor(img1,alpha=alpha,linewidth=0,rasterized=True)
        #im0.set_edgecolor('face')
        #if vmin is not None:
        #    im0 = axs[0].imshow(img1,vmin=vmin,vmax=vmax,cmap='gray')
        #else:
        #    im0 = axs[0].imshow(img1)
        #heatmap = plt.pcolor(img1) 
        #kwargs = {'format': '%.1f'}
        kwargs = {'format': '%.0f'}
        divider0 = make_axes_locatable(axs[0])
        cax0 = divider0.append_axes("right", size="20%", pad=0.05)
        cbar0 = plt.colorbar(im0, cax=cax0, **kwargs)
        axs[0].set_xlabel(xlabel)
        axs[0].set_ylabel(ylabel1)
        axs[0].set_title(title1)
        #axs[0].xaxis.set_major_locator(MaxNLocator(integer=True))
        tick_locator = ticker.MaxNLocator(nbins=3,integer=True)
        cbar0.locator = tick_locator
        cbar0.update_ticks()        
        if vmin is not None:
            im1 = axs[1].pcolor(img2,vmin=vmin,vmax=vmax,cmap='gray',alpha=alpha,linewidth=0,rasterized=True)
        else:
            im1 = axs[1].pcolor(img2,alpha=alpha,linewidth=0,rasterized=True)
        #im1.set_edgecolor('face')
        #if vmin is not None:
        #    im1 = axs[1].imshow(img2,vmin=vmin,vmax=vmax,cmap='gray')
        #else:
        #    im1 = axs[1].imshow(img2)
        divider1 = make_axes_locatable(axs[1])
        cax1 = divider1.append_axes("right", size="20%", pad=0.05)
        cbar1 = plt.colorbar(im1, cax=cax1,  **kwargs)
        #heatmap = plt.pcolor(img2) 
        axs[1].set_xlabel(xlabel)
        axs[1].set_ylabel(ylabel2)
        axs[1].set_title(title2)
        #axs[1].xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        tick_locator = ticker.MaxNLocator(nbins=3,integer=True)
        cbar1.locator = tick_locator
        cbar1.update_ticks()        
        #plt.colorbar(heatmap)        
        plt.subplots_adjust(wspace=0.3)
        if figname is not None:
            plt.savefig(figname+'.'+self.figformat, format=self.figformat)

        if show_results:
            plt.show()
        else:
            return fig,axs
        
    def filter_act(self,act,state):
        employment_status,pension,old_wage,age,time_in_state,next_wage=self.env.unwrapped.state_decode(state)
        if age<self.min_retirementage:
            if act==2:
                act=0
        
        return act

    def RL_pred_act(self,model,env,age,emp=0,elake=0,time_in_state=0,vanhapalkka=0,palkka=0,deterministic=True):
        # dynaamisen ohjelmoinnin parametrejä
    
        if emp==2:
            elake=max(780*12,elake)
            state=self.env.unwrapped.state_encode(emp,elake,0,age,time_in_state,0)
        else:
            state=self.env.unwrapped.state_encode(emp,elake,vanhapalkka,age,time_in_state,palkka)

        act, predstate = model.predict(state,deterministic=deterministic)
        act=self.filter_act(act,state)
                 
        return act

    def RL_simulate_V(self,model,env,age,emp=0,time_in_state=0,deterministic=True,
                        n_palkka=80,n_emppalkka=80,deltapalkka=1000,deltaemppalkka=1000,n_elake=40,deltaelake=1500,
                        min_wage=0,min_pension=0,deltapalkka_old=None,deltaemppalkka_old=None):
        # dynaamisen ohjelmoinnin parametrejä
        def map_elake(v,emp=1):
            return min_pension+deltaelake*v 

        def map_palkka_old(v,emp):
            if emp==0:
                return min_wage+max(0,deltapalkka_old*v)
            elif emp==1:
                return min_wage+max(0,deltaemppalkka_old*v) 

        def map_palkka(v,emp=1):
            if emp==0:
                return min_wage+max(0,deltapalkka*v) 
            elif emp==1:
                return min_wage+max(0,deltaemppalkka*v) 
    
        prev=0
        toe=0
        if emp==0:
            fake_act=np.zeros((n_palkka,n_elake))
            for el in range(n_elake):
                for p in range(n_palkka): 
                    palkka=map_palkka(p,emp=emp)
                    old_palkka=map_palkka_old(p,emp=emp)
                    elake=map_elake(el)
                    #if emp==2:
                    #    elake=max(780*12,elake)
                    #    state=self.env.state_encode(emp,elake,0,age,time_in_state,0)
                    #else:
                    state=self.unwrapped.state_encode(emp,elake,old_palkka,age,time_in_state,palkka)

                    act, predstate = model.predict(state,deterministic=deterministic)
                    act=self.filter_act(act,state)
                    fake_act[p,el]=act
        else: # emp = 1
            fake_act=np.zeros((n_emppalkka,n_elake))
            for el in range(n_elake):
                for p in range(n_emppalkka): 
                    palkka=map_palkka(p,emp=emp)
                    elake=map_elake(el)
                    old_palkka=map_palkka_old(p,emp=emp)
                    if emp==2:
                        elake=max(780*12,elake)
                        state=self.env.unwrapped.state_encode(emp,elake,0,age,time_in_state,0)
                    else:
                        state=self.env.unwrapped.state_encode(emp,elake,old_palkka,age,time_in_state,palkka)

                    act, predstate = model.predict(state,deterministic=deterministic)
                    act=self.filter_act(act,state)
                    fake_act[p,el]=act
        
                 
        return fake_act
        
    def L2error(self):
        '''
        Laskee L2-virheen havaittuun työllisyysasteen L2-virhe/vuosi tasossa
        Käytetään optimoinnissa
        '''
        L2=self.episodestats.comp_L2error()
        
        return L2
        
    def L2BudgetError(self,ref_muut,scale=1e10):
        '''
        Laskee L2-virheen budjettineutraaliuteen
        Käytetään optimoinnissa
        '''
        L2=self.episodestats.comp_budgetL2error(ref_muut,scale=scale)
        
        return L2
        
    def optimize_scale(self,target,averaged=False):
        '''
        Optimoi utiliteetin skaalaus
        Vertailupaperia varten
        '''
        
        res=self.episodestats.optimize_scale(target,averaged=averaged)
        
        print(res)
        
    def comp_aggkannusteet(self,n=None,savefile=None):
        self.episodestats.comp_aggkannusteet(self.env.unwrapped.ben,n=n,savefile=savefile)
        
    def plot_aggkannusteet(self,loadfile,baseloadfile=None,figname=None,label=None,baselabel=None):
        self.episodestats.plot_aggkannusteet(self.env.unwrapped.ben,loadfile,baseloadfile=baseloadfile,figname=figname,
                                             label=label,baselabel=baselabel)
        
    def comp_taxratios(self,grouped=True):
        return self.episodestats.comp_taxratios(grouped=grouped)
        
    def comp_verokiila(self,grouped=True):
        return self.episodestats.comp_verokiila()

    def combine_results(self,results=None):
        '''
        combine_results
        '''
 
        self.runner.combine_results(results=results)    