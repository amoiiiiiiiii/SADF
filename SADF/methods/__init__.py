from .TEXT.manager import TEXT
from .TRUST.manager import TRUST
from .MISA.manager import MISA
from .MULT.manager import MULT
from .SDIF.manager import SDIF
from .MAG_BERT.manager import MAG_BERT


method_map = {
    'text': TEXT,
    'misa': MISA,
    'mult': MULT,
    'trust': TRUST,
    'sdif': SDIF,
    'mag_bert': MAG_BERT,

}
