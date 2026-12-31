'''
Runner for making fitting with Stable Baselines 3.0

Stable Baselines does not implement ACKTR, which is a problem

PPO (8.12.2026): sama verkko kuin ACKTR:llä (arch/default_arch), oma lr-raja (LR_RAJA), minierä rollout/4,
lr-aikataulu (make_sb2_lr_schedule), entropiakerroin ja palkkion skaalaus (ScaledRewardVecEnv, PPO_REWARD_SCALE).

'''

import numpy as np
import gymnasium as gym
from stable_baselines3.common.vec_env import SubprocVecEnv,DummyVecEnv,VecEnvWrapper
from stable_baselines3 import A2C, PPO
from .lr_schedule import make_sb2_lr_schedule  # oma kopio: ei sb3_contrib-riippuvuutta (SBX-ympäristöt)
try:
    from sb3_contrib import ACKTR
except ImportError as _acktr_virhe:  # esim. SBX-ympäristö ilman sb3_contribia: PPO ja A2C toimivat silti
    _ACKTR_VIRHE = str(_acktr_virhe)

    class ACKTR:
        '''Paikkamerkki: ACKTR vaatii stable-baselines3-contrib-haaran (sb3_contrib).'''
        @staticmethod
        def _puuttuu(*args, **kwargs):
            raise ImportError('ACKTR tarvitsee paketin sb3_contrib (stable-baselines3-contrib-haara), '
                              'jota ei voitu tuoda: ' + _ACKTR_VIRHE)

        load = _puuttuu

        def __init__(self, *args, **kwargs):
            ACKTR._puuttuu()
from .sb3_layers import LayerNormMlpExtractor
from stable_baselines3.common.env_checker  import check_env as env_checker_check_env
from .utils_v3 import make_env
import torch as th
import warnings
import os
import time

#from tqdm import tqdm_notebook as tqdm
from tqdm import tqdm as tqdm
from multiprocessing import Process,Manager

from . episodestats import EpisodeStats
from . simstats import SimStats

# PPO: oletusarvot. Lifecyclen/v12_runnerin learning_rate (0.01-0.25) on ACKTR:n mittakaavassa;
# Adam-pohjaiselle PPO:lle (ja RMSprop-A2C:lle) yli LR_RAJA:n arvot korvataan oletuksilla.
PPO_LR = 3e-4
A2C_LR = 7e-4
LR_RAJA = 1e-3
PPO_MINIBATCHES = 4          # minieriä rolloutia kohden (minierän koko = rollout / PPO_MINIBATCHES)
PPO_MIN_ROLLOUT = 8192       # tätä pienempi rollout (siirtymää/päivitys) on kohinaiselle ympäristölle pieni
PPO_REWARD_SCALE = 0.1       # diskontattu tuotto v12:ssa noin 12.6 +- 5.6 -> noin 1.3 +- 0.6
PPO_VF_COEF = 0.5            # PPO:n arvohäviön kerroin, kun --vf_coef puuttuu (SB3:n oletus)


class ScaledRewardVecEnv(VecEnvWrapper):
    '''
    Kertoo palkkion vakiolla opetuksen aikana. PPO leikkaa politiikan ja arvoverkon gradientit yhdessä
    (max_grad_norm); skaalaamattomilla arvoilla (noin 12) arvohäviön gradientti on 3-10 kertaa politiikan
    gradienttia suurempi ja leikkaus on aina päällä. Vakio (ei VecNormalizea), jotta opetus on toistettava
    eikä tilastoja tarvitse tallentaa mallin mukana. Ei vaikuta politiikan simulointiin.
    '''
    def __init__(self, venv, scale: float):
        super().__init__(venv)
        self.scale = float(scale)

    def reset(self):
        return self.venv.reset()

    def step_wait(self):
        obs, rew, done, info = self.venv.step_wait()
        return obs, rew * self.scale, done, info

class runner_stablebaselines3():
    def __init__(self,environment,gamma,timestep,n_time,n_pop,
                 minimal,min_age,max_age,min_retirementage,year,episodestats,
                 gym_kwargs,version,processes=10):
        self.gamma=gamma
        self.timestep=timestep
        self.environment=environment
        self.n_time=n_time
        self.n_pop=n_pop
        self.minimal=minimal
        self.min_age=min_age
        self.max_age=max_age
        self.min_retirementage=min_retirementage
        self.year=year
        self.gym_kwargs=gym_kwargs.copy()
        self.gym_kwargs['silent']=True
        self.share_features_extractor = True
        # ACKTR: lista antaa actorille ja criticille samankokoiset erilliset rungot,
        # dict(pi=[...],vf=[...]) eri kokoiset, esim. dict(pi=[256, 256, 64],vf=[512, 256, 64])
        self.default_arch = dict(pi=[192, 128, 64], vf=[256, 256, 128]) # [256, 256, 64] # [256, 256, 16] 
        
        self.env = gym.make(self.environment,kwargs=self.gym_kwargs)
        self.n_employment,self.n_acts=self.env.unwrapped.get_n_states()
        self.state_shape = self.env.unwrapped.observation_space.shape or self.env.unwrapped.observation_space.n
        self.action_shape = self.env.unwrapped.action_space.shape or self.env.unwrapped.action_space.n
        self.save_pop = gym_kwargs['save_pop']

        self.version = self.env.unwrapped.get_lc_version()

        self.args={'gamma': gamma, 
              'version': version,
              'tau': 1.0,
              'environment': environment,
              'test': False,
              'hidden': 256,
              'n_time': n_time, 
              'timestep': timestep, 
              'n_pop': n_pop, 
              'min_age': min_age, 
              'max_age': max_age, 
              'processes': processes,
              'seed': 1,
              'debug': False,
              'lr': 0.01,
              'n_employment': self.n_employment,
              'n_acts': self.n_acts,
              'gym_kwargs': gym_kwargs,
              'startage': None,
              'rnn_steps': 20,
              'horizon': 0.99,
              'min_retirementage': min_retirementage, 
              'save_dir': 'results/',
              'simfile': 'results_'+str(year),
              'minimal': minimal,
              'render': False,
              'parttime_actions': self.env.unwrapped.setup_parttime_actions(),
              'save_pop': self.save_pop,
              'state_shape': (self.env.observation_space.shape or self.env.observation_space.n)[0],
              'year': year}

        self.episodestats=episodestats

    def check_env(self,env):
        env_checker_check_env(env, warn=True)

    def get_multiprocess_env(self,rlmodel,debug=False,arch=None,predict=False,learning_schedule='constant',learning_rate=0.5): # linear -> constant

        if arch is not None:
            print('arch',arch)

        # multiprocess environment
        if arch is not None:
            policy_kwargs = dict(activation_fn=th.nn.LeakyReLU) #, net_arch=arch) 
        else:
            policy_kwargs = dict(activation_fn=th.nn.LeakyReLU) #, net_arch=[256, 256, 16]) 
            
        n_cpu = 4

        if debug:
            n_cpu=1
            
        return policy_kwargs,n_cpu

    def setup_model(self,env,rank=1,debug=False,rlmodel='acktr',load=None,
                    deterministic=False,arch=None,predict=False,n_cpu_tf_sess=1,device="cpu"):
        '''
        USED ONLY IN SIMULATION. Loads a model for simulation.
        '''
        if rank==0:    
            print('simulating ',load)

        # multiprocess environment
        #policy_kwargs,_=self.get_multiprocess_env(rlmodel,debug=debug,arch=arch,predict=predict)

        if rlmodel in set(['a2c','A2C']):
            model = A2C.load(load, env=env, verbose=1,gamma=self.gamma, n_cpu_tf_sess=n_cpu_tf_sess,device=device)
        elif rlmodel in set(['acktr','small_acktr','lnacktr','small_lnacktr','deep_acktr','leaky_acktr','small_leaky_acktr']):
            model = ACKTR.load(load, env=env, verbose=1,gamma=self.gamma, n_cpu_tf_sess=n_cpu_tf_sess,device=device,net_arch=self.default_arch)
        elif rlmodel=='custom_acktr':
            model = ACKTR.load(load, env=env, verbose=1,gamma=self.gamma, n_cpu_tf_sess=n_cpu_tf_sess,device=device)
        elif rlmodel in set(['ppo','PPO']):
            model = PPO.load(load, env=env, verbose=1,gamma=self.gamma, n_cpu_tf_sess=n_cpu_tf_sess,device=device,net_arch=self.default_arch)
        else:
            raise ValueError('unknown model')

        return model

    @staticmethod
    def head_mask_key(env):
        '''
        ACKTR:n toimintopäiden maskaus: käytössä, jos ympäristö raportoi maskin info['head_mask']:ssa
        (make_head_mask). Vanhemmat ympäristöversiot opetetaan ilman maskausta.
        '''
        return 'head_mask' if env.has_attr('make_head_mask') else None

    @staticmethod
    def seed_model(model, seed: int) -> None:
        '''Siementää simuloinnin mallin prosessikohtaisesti (SBX-runner siementää lisäksi JAX-avaimen).'''
        model.set_random_seed(seed)

    @staticmethod
    def ppo_minibatch(rollout: int) -> int:
        '''
        PPO:n minierän koko: rollout (siirtymää päivitystä kohden, n_steps * ympäristöt) jaetaan noin
        PPO_MINIBATCHES:iin tasan menevään minierään. SB3:n oletus 64 tekisi 768 siirtymän rolloutista 120
        gradienttiaskelta. Varoittaa, jos rollout on pieni.
        '''
        rollout = int(rollout)
        if rollout < PPO_MIN_ROLLOUT:
            print(f'VAROITUS runner: PPO:n rollout {rollout} siirtymää päivitystä kohden on pieni (episodi noin 290 askelta); '
                  f'suositus vähintään {PPO_MIN_ROLLOUT}, esim. --batch 128 --nstep 64 (4 ympäristöä)')
        n_mb = PPO_MINIBATCHES
        while rollout % n_mb != 0 and n_mb < 4 * PPO_MINIBATCHES:
            n_mb += 1
        if rollout % n_mb != 0:
            n_mb = PPO_MINIBATCHES  # SB3 katkaisee viimeisen vajaan minierän
        return max(1, rollout // n_mb)

    def ppo_parametrit(self,batch: int,nstep: int,n_envs: int,learning_rate: float,learning_schedule: str,
                       gae_lambda: float,entcoef=None,max_grad_norm=None,normalize_advantage=None,vf_coef=None) -> dict:
        '''
        PPO:n hyperparametrit (SB3 ja SBX käyttävät samoja). batch on jo ympäristöä kohden (ceil(batch/n_cpu)).
        Palauttaa PPO():n / PPO.load():n avainsana-argumentit ilman verkkoa, ympäristöä ja laitetta.
        vf_coef: arvohäviön kerroin (v12_runner --vf_coef); None -> PPO_VF_COEF.
        '''
        if learning_rate>LR_RAJA:
            # Lifecyclen (0.25) ja v12_runnerin (0.01) oletukset ovat ACKTR:n mittakaavassa; PPO hajoaisi
            # niillä (lr 0.01: approx_kl 0.042 ja clip_fraction 0.41; lr 3e-4: 0.014 ja 0.14)
            print('VAROITUS runner: learning_rate {} liian suuri PPO:lle, käytetään {}'.format(learning_rate,PPO_LR))
            learning_rate = PPO_LR
        n_steps = batch*nstep
        rollout = n_steps*n_envs
        batch_size = self.ppo_minibatch(rollout)
        print('PPO: rollout {} siirtymää, minierä {}, learning rate {}, vf_coef {}'.format(rollout,batch_size,learning_rate,
              PPO_VF_COEF if vf_coef is None else vf_coef))
        params = dict(gamma=self.gamma,n_steps=n_steps,batch_size=batch_size,
                      learning_rate=make_sb2_lr_schedule(learning_rate,learning_schedule),
                      ent_coef=0.0 if entcoef is None else entcoef,vf_coef=PPO_VF_COEF if vf_coef is None else vf_coef,gae_lambda=gae_lambda,
                      max_grad_norm=0.5 if max_grad_norm is None else max_grad_norm)
        if normalize_advantage is not None:
            params['normalize_advantage'] = normalize_advantage
        return params

    def setup_rlmodel(self,rlmodel,loadname,env,batch,policy_kwargs,learning_rate,
                      cont,max_grad_norm=None,tensorboard=False,verbose=2,n_cpu=1,
                      learning_schedule='constant',vf=None,gae_lambda=0.95,device="cpu",entcoef=None,nstep=None,normalize_advantage=None,head_mask=False,arch=None): # linear -> constant
        '''
        Alustaa RL-mallin ajoa varten
        '''
        batch=max(1,int(np.ceil(batch/n_cpu)))
        full_tensorboard_log=False

        #if cont:
        #    learning_rate=0.25*learning_rate
            
        scaled_learning_rate=learning_rate
        # None-arvot korvataan oletuksilla (Lifecycle välittää None:n, jos käyttäjä ei anna arvoa)
        if nstep is None:
            nstep = 64
        if gae_lambda is None:
            gae_lambda = 0.95
        net_arch = self.default_arch if arch is None else arch
        if rlmodel in set(['a2c','A2C']) and learning_rate>LR_RAJA:
            # Lifecyclen (0.25) ja v12_runnerin (0.01) oletukset ovat ACKTR:n mittakaavassa; A2C hajoaisi niillä
            print('VAROITUS runner: learning_rate {} liian suuri mallille {}, käytetään {}'.format(learning_rate,rlmodel,A2C_LR))
            scaled_learning_rate = A2C_LR
        if rlmodel in set(['ppo','PPO']):
            scaled_learning_rate = PPO_LR if learning_rate>LR_RAJA else learning_rate  # vain tulostusta varten
            ppo_params = self.ppo_parametrit(batch,nstep,env.num_envs,learning_rate,learning_schedule,gae_lambda,
                                             entcoef=entcoef,max_grad_norm=max_grad_norm,
                                             normalize_advantage=normalize_advantage,vf_coef=vf)
        # None: ACKTR:n oletus uudelle mallille, tallennettu arvo jatkettaessa
        normadv={} if normalize_advantage is None else dict(normalize_advantage=normalize_advantage)
        # head_mask=False (oletus): kaikki toimintopäät opetetaan joka askeleella, vaikka valinta ei vaikuttaisi
        head_mask_key=self.head_mask_key(env) if head_mask else None
        print('batch {} learning rate {} scaled {} n_cpu {}'.format(batch,learning_rate,
            scaled_learning_rate,n_cpu))

        if cont:
            if rlmodel in set(['ppo','PPO']):
                # verkon rakenne (policy_kwargs) tulee tallennetusta mallista: eri policy_kwargs olisi virhe
                model = PPO.load(loadname, env=env, verbose=verbose,device=device,**ppo_params)
            elif rlmodel in set(['acktr','ACKTR','leaky_acktr','lnacktr']): # verkon rakenne tulee tallennetusta mallista
                learn_steps = batch * nstep
                if max_grad_norm is None:
                    max_grad_norm = 0.1
                kfac_clip = 0.001 # 0.001
                if vf is not None:
                    vf_coef=vf
                else:
                    vf_coef=0.01
                if entcoef is None:
                    # palkkioerot ovat pieniä ja ACKTR ei normalisoi diskreettien toimintojen
                    # advantageja, joten 0.01:n entropiabonus pitää politiikan lähes tasajakaumana
                    ent_coef=0.0
                else:
                    ent_coef=entcoef 
                # load() rakentaa lr-aikataulun learning_ratesta; pelkkä float tekisi siitä vakion,
                # joten aikataulu annetaan valmiina funktiona
                model = ACKTR.load(loadname, env=env, verbose=verbose,gamma=self.gamma,n_steps=learn_steps,kfac_clip=kfac_clip,
                                   learning_rate=make_sb2_lr_schedule(scaled_learning_rate,learning_schedule),ent_coef=ent_coef,
                                   vf_coef=vf_coef,gae_lambda=gae_lambda,max_grad_norm=max_grad_norm,device=device,net_arch=net_arch,
                                   head_mask_key=head_mask_key,**normadv)
            elif rlmodel in set(['a2c','A2C']):
                learn_steps = batch * nstep
                model = A2C.load(loadname, env=env, verbose=verbose,gamma=self.gamma,n_steps=learn_steps,learning_rate=scaled_learning_rate,
                                 gae_lambda=gae_lambda,max_grad_norm=0.5 if max_grad_norm is None else max_grad_norm,device=device)
            else:
                raise ValueError('Unknown rlmodel')
        else:
            if rlmodel in set(['ppo','PPO']):
                # sama verkko kuin ACKTR:llä (arch tai default_arch): lista = samankokoiset erilliset rungot,
                # dict(pi=[...],vf=[...]) eri kokoiset. Ilman net_archia SB3 käyttäisi verkkoa pi/vf [64, 64].
                ppo_policy_kwargs = dict(policy_kwargs, net_arch=net_arch)
                model = PPO('MlpPolicy', env, verbose=verbose,policy_kwargs=ppo_policy_kwargs,device=device,**ppo_params)
            elif rlmodel in set(['acktr','ACKTR','leaky_acktr','lnacktr']):
                learn_steps = batch * nstep
                if max_grad_norm is None:
                    max_grad_norm = 0.1
                kfac_clip = 0.001 # 0.001
                if vf is not None:
                    vf_coef=vf
                else:
                    vf_coef=0.01

                if entcoef is None:
                    ent_coef=0.0 # ks. yllä: 0.01 pitää politiikan lähes tasajakaumana
                else:
                    ent_coef=entcoef
                # ACKTR rakentaa rungon itse: aktivointi annetaan ACKTR:n omana argumenttina,
                # policy_kwargsin activation_fn ei vaikuttaisi runkoon (net_arch on tyhjä)
                acktr_policy_kwargs = dict(policy_kwargs)
                activation_fn = acktr_policy_kwargs.pop('activation_fn', th.nn.Tanh)
                if rlmodel=='lnacktr':
                    if isinstance(net_arch,dict):
                        raise ValueError('lnacktr tukee vain samankokoisia runkoja (arch lista)')
                    # koko runko (Linear -> LayerNorm -> aktivointi) on extractorissa, joten
                    # ACKTR:n oma MLP jätetään tyhjäksi
                    trunk = dict(net_arch=(),features_extractor_class=LayerNormMlpExtractor,
                                 features_extractor_kwargs=dict(net_arch=net_arch,activation_fn=activation_fn))
                else:
                    trunk = dict(net_arch=net_arch)
                model = ACKTR('MlpPolicy', env, verbose=verbose,gamma=self.gamma,n_steps=learn_steps,kfac_clip=kfac_clip,learning_rate=scaled_learning_rate,ent_coef=ent_coef,
                            max_grad_norm=max_grad_norm,gae_lambda=gae_lambda,vf_coef=vf_coef,policy_kwargs=acktr_policy_kwargs,device=device,
                            activation_fn=activation_fn,lr_schedule=learning_schedule,head_mask_key=head_mask_key,**normadv,**trunk)
            elif rlmodel in set(['a2c','A2C']):
                learn_steps = batch * nstep
                model = A2C('MlpPolicy', env, verbose=verbose,gamma=self.gamma,n_steps=learn_steps,learning_rate=scaled_learning_rate,
                        gae_lambda=gae_lambda,max_grad_norm=0.5 if max_grad_norm is None else max_grad_norm,policy_kwargs=policy_kwargs,device=device)
            else:
                raise ValueError('Unknown rlmodel')
                            
        return model
        
    def train(self,train=False,debug=False,steps=20_000,cont=False,rlmodel='dqn',
                save='saved/malli',pop=None,batch=1,max_grad_norm=None,learning_rate=0.25,
                start_from=None,max_n_cpu=1000,use_vecmonitor=False,
                bestname='tmp/best2',use_callback=False,log_interval=100,verbose=1,plotdebug=False,
                learning_schedule='constant',vf=None,arch=None,gae_lambda=None,processes=None,entcoef=None,
                nstep=None,normalize_advantage=None,head_mask=False,n_cpu=None,device='cpu',torch_threads=1,
                reward_scale=None): # linear -> constant
        '''
        Opetusrutiini

        n_cpu: rinnakkaisten ympäristöjen määrä. None: oletus 4, enintään processes
        device: torch-laite opetukseen, esim. 'cpu' tai 'mps'
        reward_scale: palkkion kerroin opetuksessa (ScaledRewardVecEnv). None: PPO:lle PPO_REWARD_SCALE,
            muille 1.0 (ACKTR:n vf_coef ja kfac_clip on viritetty skaalaamattomille palkkioille)
        '''
        if use_callback:
            raise NotImplementedError('use_callback ei ole tuettu (callbackia ei ole toteutettu)')
        self.best_mean_reward, self.n_steps = -np.inf, 0

        if pop is not None:
            self.n_pop=pop

        self.rlmodel=rlmodel
        self.bestname=bestname

        print('rlmodel',rlmodel)

        if processes is not None:
            self.args['processes']=processes

        pop=1 # self.n_pop
        self.episodestats.reset(self.timestep,self.n_time,self.n_employment,pop,
                                self.env,self.minimal,self.min_age,self.max_age,self.min_retirementage,self.year)

        # multiprocess environment
        policy_kwargs,default_n_cpu=self.get_multiprocess_env(self.rlmodel,debug=debug,arch=arch)  

        self.savename=save

        if n_cpu is None:
            n_cpu=min(max_n_cpu,default_n_cpu)

            if self.args['processes'] is not None:
                n_cpu = min(self.args['processes'],n_cpu)
        elif n_cpu<1:
            raise ValueError('n_cpu must be at least 1')
        elif debug:
            n_cpu=1

        print('n_cpu',n_cpu)

        if debug:
            print('use_vecmonitor',use_vecmonitor)
            print('use_callback',use_callback)

        gkwargs=self.gym_kwargs.copy()
        gkwargs.update({'train':True})
    
        nonvec=False
        if nonvec:
            env=self.env
        else:
            env = SubprocVecEnv([lambda i=i: make_env(self.environment, i, gkwargs) for i in range(n_cpu)], start_method='spawn')

        if reward_scale is None:
            reward_scale = PPO_REWARD_SCALE if rlmodel in set(['ppo','PPO']) else 1.0
        if reward_scale != 1.0:
            print('palkkion skaalaus opetuksessa',reward_scale)
            env = ScaledRewardVecEnv(env, reward_scale)

        # Pääprosessin torch-säikeet kilpailevat SubprocVecEnv-työprosessien kanssa samoista ytimistä.
        # Pienellä MLP:llä yksi säie on nopein (mitattu 1114 -> 1645 fps, 10 työprosessia).
        prev_threads = th.get_num_threads()
        try:
            model=self.setup_rlmodel(self.rlmodel,start_from,env,batch,policy_kwargs,learning_rate,
                                    cont,max_grad_norm=max_grad_norm,verbose=verbose,n_cpu=n_cpu,
                                    learning_schedule=learning_schedule,vf=vf,gae_lambda=gae_lambda,entcoef=entcoef,nstep=nstep,normalize_advantage=normalize_advantage,head_mask=head_mask,
                                    device=device,arch=arch)
            print('training..')
            th.set_num_threads(torch_threads)
            model.learn(total_timesteps=steps, log_interval=log_interval)
            model.save(save)
            print('done')
        finally:
            # palautetaan säikeet ja suljetaan työprosessit myös virheen tai keskeytyksen jälkeen
            th.set_num_threads(prev_threads)
            env.close()
        del env


    @staticmethod
    def runner_info(rlmodel=None) -> str:
        '''Runnerin ja kirjaston tunniste simulointitulosteeseen ja tulostiedostoon (EpisodeStats.set_run_info).'''
        import stable_baselines3
        txt = f'SB3 (runner_stablebaselines3, stable-baselines3 {stable_baselines3.__version__}'
        if rlmodel is not None and 'acktr' in str(rlmodel).lower():
            import sb3_contrib
            txt += f', sb3_contrib {sb3_contrib.__version__}'
        return txt + ')'

    def simulate(self,debug=False,rlmodel='acktr',load=None,pop=None,startage=None,
                 deterministic=False,save='results/testsimulate',arch=None,set_seed=False,render=False,processes=None):

        if processes is not None:
            self.args['processes']=processes

        args=self.args.copy()
        args['debug']=debug
        args['rlmodel']=rlmodel
        args['load']=load
        args['pop']=pop
        args['startage']=startage
        args['deterministic']=deterministic
        args['save']=save
        args['arch']=arch
        args['set_seed']=set_seed
        # set_seed=False: joka simuloinnille uusi satunnainen perussiemen (tulostetaan toistoa varten);
        # True: kiinteä siemen args['seed'], jolloin samalla mallilla saadaan identtinen simulointi
        if not set_seed:
            args['seed'] = int(np.random.SeedSequence().entropy % 1_000_000_000)
        print('simulation seed',args['seed'])
        print(f'simulointi: runneri {self.runner_info(rlmodel)}, algoritmi {rlmodel}, malli {load}')
        args['render']=render
        args['simfile']=save

        if render:  
            args['processes'] = 1 

        gkwargs=self.args['gym_kwargs'].copy()
        gkwargs.update({'train':False})
        
        #pop = 100 # self.n_pop
        #self.episodestats.reset(self.timestep,self.n_time,self.n_employment,pop,
        #                        self.env,self.minimal,self.min_age,self.max_age,self.min_retirementage,self.year)

        n_pop = int(args['pop'])
        num_procs = max(1, int(args['processes']))
        per_process = int(np.ceil(n_pop / num_procs / 2)) * 2
        num_procs = int(np.ceil(n_pop / per_process))  # ei käynnistetä tyhjiä prosesseja
        args['n_sim_procs'] = num_procs # combine_episodestats yhdistää täsmälleen nämä rank-tiedostot

        print('simulating', n_pop, 'agents with', num_procs, 'processes')

        with Manager() as manager:
            # kukin prosessi kirjoittaa vain omaan avaimeensa (rank -> simuloitu määrä),
            # joten yhteistä laskuria ei kasvateta kilpailevasti
            info = manager.dict()

            proclist = []
            pop_left = n_pop
            for rank in range(num_procs):
                sim_num = min(per_process, pop_left)
                if sim_num <= 0:
                    break
                pop_left -= sim_num
                print('****', 'rank', rank, 'sim_num', sim_num, 'pop_left', pop_left)
                p = Process(target=self.simulate_single,
                            args=(rank, args, gkwargs, sim_num, info))
                p.start()
                proclist.append(p)

            # edistymispalkki pääprosessissa: summaa kaikkien prosessien laskurit, kunnes kaikki ovat valmiita
            with tqdm(total=n_pop, desc='Population', leave=True, unit=" p") as pbar:
                shown = 0
                while True:
                    alive = any(p.is_alive() for p in proclist)
                    done = min(n_pop, sum(info.values()))
                    pbar.update(done - shown)
                    shown = done
                    if not alive:
                        break
                    time.sleep(0.5)

            for p in proclist:
                p.join()

            for rank, p in enumerate(proclist):
                if p.exitcode != 0:
                    print('warning: rank', rank, 'exited with code', p.exitcode)

        self.combine_episodestats(args)
        
        print('done')        
            
    def simulate_single(self, rank, args, kwargs, n_pop_single, procinfo):
        '''
        An own process for each simulation unit
        '''

        render = args['render']
        deterministic = args['deterministic']
        debug = args['debug']
        #savefile=args['save_dir']+args['simfile']+'_rank_'+str(rank)
        savefile=args['simfile']+'_rank_'+str(rank)

        seed = 20_000 + rank*100 # must not be identical to train seed
        # parametrit tulostaa vain prosessin 0 simulointiympäristö (ellei silent), muut ympäristöt ovat hiljaa
        silent_kwargs = dict(kwargs,silent=True)
        env_kwargs = kwargs if rank==0 else silent_kwargs
        envlist = [lambda: make_env(args['environment'],seed+i,kwargs=env_kwargs) for i in range(1)]
        env = DummyVecEnv(envlist)

        if rank==0:
            print('sim_single',rank)
            print('pop',args['pop'],'procs',args['processes'])
            print('savefile',savefile)
            print('version',env.env_method('get_lc_version',indices=[0])[0])

        #if hasattr(env.unwrapped, 'get_lc_twoperson'):
        if env.env_method('get_lc_twoperson',indices=[0])[0]:
            n_add=2
        else:  # increase by 1
            n_add=1

        model=self.setup_model(env,rank=rank,debug=args['debug'],rlmodel=args['rlmodel'],load=args['load'],
                 deterministic=args['deterministic'],arch=args['arch'],predict=True,n_cpu_tf_sess=1)

        # Siemen asetetaan vasta latauksen jälkeen: load() kutsuu set_random_seed(mallin seed),
        # joka muuten ylikirjoittaisi envin siemenen ja tekisi kaikista prosesseista identtisiä.
        # set_random_seed siementää envin lisäksi torchin, numpyn ja action spacen prosessikohtaisesti.
        self.seed_model(model, args['seed'] + rank + 10_000_000)

        if args['startage'] is not None:
            env.env_method('set_startage',args['startage'])

        #states,infox = env.reset()
        states = env.reset()

        if rank == 0:
            print('predict',rank)
            if render:
                env.render()

        epienv = gym.make(args['environment'],kwargs=silent_kwargs) # make a local (unshared) environment
        episodestats = SimStats(args['timestep'],args['n_time'],args['n_employment'],n_pop_single,
                            epienv,args['minimal'],args['min_age'],args['max_age'],args['min_retirementage'],
                            version=args['version'],params=args['gym_kwargs'],year=args['year'],gamma=args['gamma'],
                            silent=True,parttime_actions=args['parttime_actions'],save_pop=args['save_pop'])
        episodestats.init_variables()
        episodestats.set_run_info(algorithm=args['rlmodel'],runner=self.runner_info(args['rlmodel']),model=args['load'])

        procinfo[rank] = 0

        k=0
        n=0
        pred=0
        while n<n_pop_single:
            act, predstate = model.predict(states,deterministic=deterministic)
            newstate, rewards, dones, infos = env.step(act)
            # 
            # print('rank',rank,'k',k,'age',state_decode_dict['age'],'n',n,n_pop_single,dones)
            # newstate,rewards,terminated,truncated,infos = env.step(act)
            # done = terminated or truncated
            if n<n_pop_single: # do not save extras
                if dones[k]:
                    #state_decode_dict = epienv.unwrapped.states.state_decode_dict(newstate[0])
                    #print('rank',rank,'k',k,'age',state_decode_dict['age'],'n',n,n_pop_single,dones[0],infos[k]['terminal_observation'])
                    #print('rank',rank,'k',k,'n',n,n_pop_single)
                    episodestats.add(n,act[k],rewards[k],states[k],infos[k]['terminal_observation'],infos[k])
                    # episodestats.add(n,act[k],rewards[k],states[k],newstate[k],infos[k]) # needed?
                    n += n_add
                    procinfo[rank] = n # edistymispalkki pääprosessissa lukee tämän
                    #else:
                    #    print('rank',rank,'n',n,'pop',procinfo['pop'],'pred',pred)
                else:
                    episodestats.add(n,act[k],rewards[k],states[k],newstate[k],infos[k])
    
            states = newstate

        if rank==0:
            print('saving results...')

        episodestats.scale_sim()
        episodestats.save_sim(savefile)

        env.close()
        epienv.close()

        return 1


    def combine_results(self,results=None):
        print('Combining results...')
        self.combine_episodestats(self.args,results=results)
        print('done')

    def combine_episodestats(self,args,results=None):
        if results is None:
            save=args['simfile']+'_rank_'
        else:
            save=results+'_rank_'

        # Yhdistettävien rank-tiedostojen määrä: simulate() kertoo käynnistettyjen prosessien määrän,
        # joka voi olla pienempi kuin processes. Erillisessä combine_results-kutsussa lasketaan
        # peräkkäiset olemassa olevat tiedostot rank 0:sta alkaen.
        n_procs = args.get('n_sim_procs')
        if n_procs is None:
            n_procs = 0
            while os.path.exists(save+str(n_procs)):
                n_procs += 1
            if n_procs == 0:
                raise FileNotFoundError(f'combine_episodestats: no rank files {save}0...')
        print(f'combining {n_procs} rank files')

        base=SimStats(args['timestep'],args['n_time'],args['n_employment'],args['n_pop'],
                            self.env,args['minimal'],args['min_age'],args['max_age'],args['min_retirementage'],
                            version=args['version'],params=args['gym_kwargs'],year=args['year'],gamma=args['gamma'],
                            silent=True,save_pop=args['save_pop'],parttime_actions=args['parttime_actions'])
        base.load_sim(save+'0')
        eps=SimStats(args['timestep'],args['n_time'],args['n_employment'],args['n_pop'],
                            self.env,args['minimal'],args['min_age'],args['max_age'],args['min_retirementage'],
                            version=args['version'],params=args['gym_kwargs'],year=args['year'],gamma=args['gamma'],
                            silent=True,save_pop=args['save_pop'],parttime_actions=args['parttime_actions'])
        for k in range(1,n_procs):
            eps.load_sim(save+str(k))
            base.append_episodestat(eps)

        base.rescale_sim_with_procs(n_procs)

        if results is None:
            base.save_sim(args['simfile']+'_combined')
        else:
            base.save_sim(results+'_combined')

        # remove rank files
        for k in range(0,n_procs):
            os.remove(save+str(k))
