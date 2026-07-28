import torch
import torch.testing as tt
import training_utils
import inspect

def unit_test_track_batch_loss():
    device = torch.device('cuda')

    loss_1_value = torch.tensor([10.], device = device)
    loss_2_value = torch.tensor([20.], device = device)
    composite_loss_dict = {'loss_1': {'loss': loss_1_value, 'loss_weight': 0.1}, 'loss_2': {'loss': loss_2_value, 'loss_weight': 0.2}}
    batch_size = 20
    batch_loss_dict = training_utils.track_batch_loss(composite_loss_dict=composite_loss_dict, batch_size = batch_size, device = device)
    print('0th iteration', batch_loss_dict)
    tt.assert_close(batch_loss_dict['loss_1'], torch.tensor([[loss_1_value.item(), batch_size]], device = device)) 
    tt.assert_close(batch_loss_dict['loss_2'], torch.tensor([[loss_2_value.item(), batch_size]], device = device)) 

    loss_1_value_1 = torch.tensor([30.], device = device)
    loss_2_value_1 = torch.tensor([32.], device = device)
    composite_loss_dict_1 = {'loss_1': {'loss': loss_1_value_1, 'loss_weight': 0.1}, 'loss_2': {'loss': loss_2_value_1, 'loss_weight': 0.2}}
    batch_size_1 = 5
    batch_loss_dict = training_utils.track_batch_loss(composite_loss_dict=composite_loss_dict_1, batch_size = batch_size_1, device = device, batch_loss_dict=batch_loss_dict)
    print('1st iteration', batch_loss_dict)
    tt.assert_close(batch_loss_dict['loss_1'], torch.tensor([[loss_1_value.item(), batch_size], [loss_1_value_1.item(), batch_size_1]], device = device)) 
    tt.assert_close(batch_loss_dict['loss_2'], torch.tensor([[loss_2_value.item(), batch_size], [loss_2_value_1.item(), batch_size_1]], device = device)) 

    print('{} passed'.format(inspect.currentframe().f_code.co_name))


def unit_test_compute_epoch_loss():

    device = torch.device('cuda')

    loss_1_value = torch.tensor([10.], device = device)
    loss_2_value = torch.tensor([15.], device = device)
    composite_loss_dict = {'loss_1': {'loss': loss_1_value, 'loss_weight': 0.1}, 'loss_2': {'loss': loss_2_value, 'loss_weight': 0.2}}
    batch_size = 20
    batch_loss_dict = training_utils.track_batch_loss(composite_loss_dict=composite_loss_dict, batch_size = batch_size, device = device)
    print('0th iteration', batch_loss_dict)
    tt.assert_close(batch_loss_dict['loss_1'], torch.tensor([[loss_1_value.item(), batch_size]], device = device)) 
    tt.assert_close(batch_loss_dict['loss_2'], torch.tensor([[loss_2_value.item(), batch_size]], device = device)) 

    loss_1_value_1 = torch.tensor([30.], device = device)
    loss_2_value_1 = torch.tensor([32.], device = device)
    composite_loss_dict_1 = {'loss_1': {'loss': loss_1_value_1, 'loss_weight': 0.1}, 'loss_2': {'loss': loss_2_value_1, 'loss_weight': 0.2}}
    batch_size_1 = 5
    batch_loss_dict = training_utils.track_batch_loss(composite_loss_dict=composite_loss_dict_1, batch_size = batch_size_1, device = device, batch_loss_dict=batch_loss_dict)
    print('1st iteration', batch_loss_dict)
    tt.assert_close(batch_loss_dict['loss_1'], torch.tensor([[loss_1_value.item(), batch_size], [loss_1_value_1.item(), batch_size_1]], device = device)) 
    tt.assert_close(batch_loss_dict['loss_2'], torch.tensor([[loss_2_value.item(), batch_size], [loss_2_value_1.item(), batch_size_1]], device = device)) 

    loss_1_gt = torch.tensor([(loss_1_value * batch_size + loss_1_value_1 * batch_size_1) / (batch_size + batch_size_1)], device = device)
    loss_2_gt = torch.tensor([(loss_2_value * batch_size + loss_2_value_1 * batch_size_1) / (batch_size + batch_size_1)], device = device)
    epoch_loss_dict = training_utils.compute_epoch_loss(batch_loss_dict)
    print('epoch loss dict', epoch_loss_dict)

    tt.assert_close(loss_1_gt, epoch_loss_dict['loss_1']['loss'])
    tt.assert_close(loss_2_gt, epoch_loss_dict['loss_2']['loss'])

    print('{} passed'.format(inspect.currentframe().f_code.co_name))

    


if __name__ == "__main__":
    unit_test_compute_epoch_loss()