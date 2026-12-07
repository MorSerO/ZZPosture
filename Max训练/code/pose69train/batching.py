"""Batch settings for the full-size local flash image training stages."""

FLASH_IMAGE_STAGES = ('pretrain', 'warmup', 'distill', 'finetune')
FLASH_EFFECTIVE_BATCH = 64
FLASH_MICROBATCHES = (1, 2, 4, 8, 16, 32, 64)


def flash_accumulation(batch_size):
    if type(batch_size) is not int or batch_size not in FLASH_MICROBATCHES:
        raise ValueError('本机 flash 微批次可选 1、2、4、8、16、32、64。')
    return FLASH_EFFECTIVE_BATCH // batch_size


def valid_flash_batch(params):
    try:
        return type(params['grad_accum']) is int and params['grad_accum'] == flash_accumulation(params['batch_size'])
    except (KeyError, TypeError, ValueError):
        return False
