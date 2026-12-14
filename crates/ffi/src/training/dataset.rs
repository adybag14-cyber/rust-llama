//! Token datasets own sparse I32 labels and ordinary CPU tensor payloads.
//! We admit only whole-example shards. This is not a general graph dataset.
use super::*;

pub struct Dataset {
    pub(super) width: usize,
    pub(super) count: usize,
    inputs: Tensor,
    labels: Tensor,
}
impl Dataset {
    pub(super) fn tokens(&self) -> Result<(Vec<u32>, Vec<u32>)> {
        Ok((self.inputs.tokens()?, self.labels.tokens()?))
    }
}

ffi!(
    ggml_opt_dataset_init(
        input_type: i32,
        label_type: i32,
        input_width: i64,
        label_width: i64,
        count: i64,
        shard: i64,
    ) -> *mut Dataset,
    ptr::null_mut(),
    {
        if input_type != I32
            || label_type != I32
            || input_width != label_width
            || shard != 1
            || !(1..=8192).contains(&input_width)
            || count <= 0
        {
            return Err(
                "training requires equal, nonempty I32 token and label rows, one example per shard"
                    .into(),
            );
        }
        let width = input_width as usize;
        let count = usize::try_from(count).map_err(|_| "dataset count too large")?;
        let inputs = Tensor::dataset("data", width, count)?;
        let labels = Tensor::dataset("labels", width, count)?;
        Ok(Box::into_raw(Box::new(Dataset {
            width,
            count,
            inputs,
            labels,
        })))
    }
);
ffi!(ggml_opt_dataset_free(dataset: *mut Dataset) -> (), (), {
    if !dataset.is_null() {
        // SAFETY: foreign contract requires an owning handle, exactly once.
        drop(unsafe { Box::from_raw(dataset) });
    }
    Ok(())
});
ffi!(ggml_opt_dataset_ndata(dataset: *mut Dataset) -> i64, 0, {
    Ok(unsafe { reference(dataset)? }.count as i64)
});
ffi!(
    ggml_opt_dataset_data(dataset: *mut Dataset) -> *mut GgmlTensor,
    ptr::null_mut(),
    { Ok(unsafe { reference(dataset)? }.inputs.ptr()) }
);
ffi!(
    ggml_opt_dataset_labels(dataset: *mut Dataset) -> *mut GgmlTensor,
    ptr::null_mut(),
    { Ok(unsafe { reference(dataset)? }.labels.ptr()) }
);
ffi!(
    ggml_opt_dataset_get_batch_host(
        dataset: *mut Dataset,
        inputs: *mut c_void,
        bytes: usize,
        labels: *mut c_void,
        index: i64,
    ) -> (),
    (),
    {
        let d = unsafe { reference(dataset)? };
        let stride = d.width * 4;
        if !bytes.is_multiple_of(stride) || bytes == 0 || inputs.is_null() || labels.is_null() {
            return Err("token and label buffers must hold a whole number of examples".into());
        }
        let offset = usize::try_from(index)
            .ok()
            .and_then(|i| i.checked_mul(bytes))
            .ok_or("invalid dataset batch index")?;
        let end = offset.checked_add(bytes).ok_or("dataset batch overflow")?;
        if end > d.count * stride {
            return Err("dataset batch exceeds example count".into());
        }
        d.inputs.check()?;
        d.labels.check()?;
        for (t, out) in [(&d.inputs, inputs), (&d.labels, labels)] {
            tensor::checked(t.ptr(), |a| {
                // SAFETY: the source span is checked against the dataset. The
                // caller supplies disjoint writable byte buffers of this size.
                unsafe { ptr::copy_nonoverlapping(a.data.add(offset), out.cast::<u8>(), bytes) };
                Ok(())
            })?;
        }
        Ok(())
    }
);
