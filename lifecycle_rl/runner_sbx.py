'''
Runner Stable Baselines Jax (SBX) -kirjastolle: PPO JAX/Flax-toteutuksella. Käyttö: Lifecycle(library=4, ...)
ja rlmodel='ppo'.

Perii runner_stablebaselines3:n: rinnakkaiset ympäristöt, palkkion skaalaus (ScaledRewardVecEnv), PPO:n
hyperparametrit (ppo_parametrit: lr-raja, minierä, lr-aikataulu, entropia), simulointi ja tulosten
yhdistäminen ovat samat. Vain mallin luonti, lataus ja simuloinnin siementäminen eroavat.

- SBX:ssä ei ole ACKTR:ää eikä A2C:tä, joten tuettu malli on vain PPO.
- Verkko on sama kuin SB3:ssa (arch tai default_arch, dict(pi=[...],vf=[...])); aktivointi flax.linen.leaky_relu
  (sama kulmakerroin 0.01 kuin torchin LeakyReLU:ssa).
- head_mask ei ole käytössä (SBX-PPO opettaa kaikki toimintopäät).
- Uusi malli: ortho_init=True kuten SB3:ssa (toimintopään viimeinen kerros pienellä alustuksella -> aloituspolitiikka
  lähes tasajakauma). SBX:n oletus on False. Jatkettaessa verkko ja alustus tulevat tallennetusta mallista.
- vf_coef (v12_runner --vf_coef) välitetään PPO:lle kuten SB3:ssa. SBX:ssä actorilla ja criticillä on omat
  Adam-optimoijat ja oma gradientin normin leikkaus (max_grad_norm kummallekin erikseen; SB3 leikkaa yhteisen
  gradientin), joten vf_coef vaikuttaa lähinnä leikkaukseen, ja samalla oppimisnopeudella politiikan askel on
  yleensä suurempi kuin SB3:ssa.
- Lokin entropy_loss, value_loss ja pg_loss ovat viimeisen minierän arvoja; value_loss sisältää kertoimen vf_coef.
- Malli tallennetaan cloudpicklellä (politiikka jitattuine funktioineen), joten tiedosto on sidottu sbx-rl-, jax- ja
  flax-versioihin: kirjastojen päivitys voi estää vanhojen mallien lataamisen.
- Mallit ovat JAX/Flax-malleja eivätkä yhteensopivia SB3 (torch) -mallien kanssa: opetus alkaa alusta.
- sbx tuodaan vasta käytettäessä, joten Lifecycle toimii ilman sbx-rl:ää muilla library-arvoilla.
  Asennus: pip install sbx-rl (sbx-rl 0.28: jax<0.12, Python 3.10-3.13).

Testattu sbx-rl 0.28.0:lla ja jax 0.11.2:lla (py313): uusi malli, jatko-opetus ja simulointi.
'''

import numpy as np

from .runner_stablebaselines3 import runner_stablebaselines3

PPO_MALLIT = {'ppo', 'PPO'}


def tuo_sbx():
    '''Palauttaa (sbx, flax.linen, jax); selkeä virhe, jos sbx-rl puuttuu.'''
    try:
        import sbx
        import flax.linen as nn
        import jax
    except ImportError as e:
        raise ImportError('SBX-runner (library=4) tarvitsee paketin sbx-rl: pip install sbx-rl '
                          '(vaatii jaxin; sbx-rl 0.28 tukee Pythonia 3.10-3.13). Alkuperäinen virhe: ' + str(e)) from e
    return sbx, nn, jax


def tarkista_malli(rlmodel: str) -> None:
    if rlmodel not in PPO_MALLIT:
        raise ValueError(f"SBX-runner tukee vain PPO:ta (rlmodel='ppo'), ei mallia {rlmodel!r}; "
                         "ACKTR ja A2C: library=3")


class runner_sbx(runner_stablebaselines3):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def setup_rlmodel(self,rlmodel,loadname,env,batch,policy_kwargs,learning_rate,
                      cont,max_grad_norm=None,tensorboard=False,verbose=2,n_cpu=1,
                      learning_schedule='constant',vf=None,gae_lambda=0.95,device="cpu",entcoef=None,nstep=None,
                      normalize_advantage=None,head_mask=False,arch=None):
        '''
        Alustaa SBX-PPO:n opetusta varten. policy_kwargs (torch-aktivointi) ja device jätetään huomiotta.
        '''
        tarkista_malli(rlmodel)
        sbx, nn, _ = tuo_sbx()
        if head_mask:
            print('VAROITUS runner_sbx: head_mask ei ole käytössä SBX-PPO:lla')

        batch = max(1, int(np.ceil(batch/n_cpu)))  # ympäristöä kohden, kuten SB3-runnerissa
        nstep = 64 if nstep is None else nstep
        gae_lambda = 0.95 if gae_lambda is None else gae_lambda
        params = self.ppo_parametrit(batch,nstep,env.num_envs,learning_rate,learning_schedule,gae_lambda,
                                     entcoef=entcoef,max_grad_norm=max_grad_norm,
                                     normalize_advantage=normalize_advantage,vf_coef=vf)
        if cont:
            # verkko tulee tallennetusta mallista
            model = sbx.PPO.load(loadname, env=env, verbose=verbose, **params)
        else:
            net_arch = self.default_arch if arch is None else arch
            model = sbx.PPO('MlpPolicy', env, verbose=verbose,
                            policy_kwargs=dict(net_arch=net_arch, activation_fn=nn.leaky_relu, ortho_init=True),
                            **params)
        return model

    def setup_model(self,env,rank=1,debug=False,rlmodel='ppo',load=None,
                    deterministic=False,arch=None,predict=False,n_cpu_tf_sess=1,device="cpu"):
        '''
        USED ONLY IN SIMULATION. Lataa SBX-mallin simulointia varten.
        '''
        tarkista_malli(rlmodel)
        sbx, _, _ = tuo_sbx()
        if rank == 0:
            print('simulating (SBX) ', load)
        return sbx.PPO.load(load, env=env, verbose=1)

    @staticmethod
    def runner_info(rlmodel=None) -> str:
        '''Runnerin ja kirjaston tunniste simulointitulosteeseen ja tulostiedostoon.'''
        sbx, _, jax = tuo_sbx()
        return f'SBX (runner_sbx, sbx-rl {getattr(sbx, "__version__", "?")}, jax {jax.__version__})'

    @staticmethod
    def seed_model(model, seed: int) -> None:
        '''
        SBX:n set_random_seed asettaa vain algoritmin JAX-avaimen. Toimintojen arvonta (predict,
        deterministic=False) käyttää politiikan omaa avainta, joka on johdettu mallia rakennettaessa; ilman
        uudelleensiementämistä kaikki simulointiprosessit arpoisivat samat toiminnot.
        '''
        _, _, jax = tuo_sbx()
        model.set_random_seed(seed)
        model.policy.key = jax.random.PRNGKey(int(seed) % (2**31))
        model.policy.reset_noise()
