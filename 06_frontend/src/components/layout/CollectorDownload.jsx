import React, { useEffect, useRef, useState } from 'react';
import { IconDownload, IconHelpCircle } from '../common/Icons';
import { COLLECTOR_DOWNLOAD_URL } from '../../utils/constants';

const STEPS = [
  'Download and run HDDCollector-Setup.exe on the PC to check (Windows asks for administrator rights).',
  'Click "Install and start collecting". It reads every disk once a day, 5 minutes after start-up and at 12:00.',
  'After 30 days, open HDD Data Collector from the Start menu and click "Export CSV".',
  'Upload that CSV on the Causal XAI prediction page. "Export Excel" gives a copy to read.',
];

const CollectorDownload = () => {
  const [open, setOpen] = useState(false);
  const wrapperRef = useRef(null);

  useEffect(() => {
    if (!open) return undefined;
    const onClick = (event) => {
      if (wrapperRef.current && !wrapperRef.current.contains(event.target)) setOpen(false);
    };
    const onKey = (event) => {
      if (event.key === 'Escape') setOpen(false);
    };
    document.addEventListener('mousedown', onClick);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onClick);
      document.removeEventListener('keydown', onKey);
    };
  }, [open]);

  return (
    <div className="ui-collector" ref={wrapperRef}>
      <a
        className="ui-btn ui-btn--outline ui-btn--sm ui-collector__download"
        href={COLLECTOR_DOWNLOAD_URL}
        download
        title="Download the HDD Data Collector for Windows"
      >
        <IconDownload size={16} />
        <span className="ui-collector__label">Data collector</span>
      </a>
      <button
        type="button"
        className="ui-icon-btn ui-collector__help"
        onClick={() => setOpen((value) => !value)}
        aria-label="How the HDD Data Collector works"
        aria-expanded={open}
        aria-controls="collector-help"
      >
        <IconHelpCircle size={18} />
      </button>
      {open && (
        <div id="collector-help" className="ui-collector__popover" role="dialog" aria-label="HDD Data Collector">
          <p className="ui-collector__title">HDD Data Collector</p>
          <p className="ui-collector__lead">
            A small Windows program that records your disks' SMART health data every day,
            so you can export 30 days and get a failure-risk prediction.
          </p>
          <ol className="ui-collector__steps">
            {STEPS.map((step) => (
              <li key={step}>{step}</li>
            ))}
          </ol>
          <p className="ui-collector__note">
            Data stays on the PC until you export it. Predictions are reliable only for Seagate
            ST12000NM0008 hard disks, the model they were trained on. Windows may warn about an
            unknown publisher; choose "More info" and then "Run anyway".
          </p>
        </div>
      )}
    </div>
  );
};

export default CollectorDownload;
